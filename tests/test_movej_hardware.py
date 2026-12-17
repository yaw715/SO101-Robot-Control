"""无需串口，覆盖 MoveJ 的编码器、位置下发及停止路径。"""

import json
from collections import deque
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from config.robot_config import ARM_JOINT_NAMES, PROJECT_ROOT, URDF_PATH
from so101.hardware import movej
from so101.hardware.movej import ArmConfig, execute_movej
from so101.model.pinocchio_model import SO101PinocchioModel
from so101.motion import SO101MotionPlanner


class FakeBus:
    def __init__(self):
        self.registers = {
            "Present_Position": np.full(5, 2048),
            "Min_Position_Limit": np.zeros(5),
            "Max_Position_Limit": np.full(5, 4095),
            "Operating_Mode": np.zeros(5),
            "Torque_Enable": np.zeros(5),
            "Moving": np.zeros(5),
            "Status": np.zeros(5),
        }
        self.writes = []
        self.stalled = False

    def sync_read(self, name, motors, *, normalize):
        assert not normalize and motors == ARM_JOINT_NAMES
        return dict(zip(motors, self.registers[name]))

    def sync_write(self, name, values, *, normalize):
        assert not normalize and name == "Goal_Position"
        assert list(values) == ARM_JOINT_NAMES
        target = np.array(list(values.values()))
        self.registers[name] = target
        self.writes.append(target)
        if not self.stalled:
            self.registers["Present_Position"] = target

    def enable_torque(self, motors):
        assert motors == ARM_JOINT_NAMES
        np.testing.assert_array_equal(self.writes[0], self.registers["Present_Position"])
        self.registers["Torque_Enable"][:] = 1


@pytest.fixture
def config(tmp_path):
    path = tmp_path / "movej.json"
    path.write_text(json.dumps({
        "port": "FAKE", "motor_ids": [1, 2, 3, 4, 5],
        "reference_counts": [2048] * 5, "reference_deg": [0] * 5,
        "signs": [1, -1, 1, -1, 1],
        "min_counts": [600] * 5, "max_counts": [3500] * 5,
        "velocity_deg_s": [20] * 5, "acceleration_deg_s2": [60] * 5,
        "jerk_deg_s3": [200] * 5,
    }))
    return ArmConfig.load(path)


@pytest.fixture
def run(config, monkeypatch):
    planner = SO101MotionPlanner(SO101PinocchioModel(URDF_PATH))
    cancel = Event()
    clock = 0.0

    def wait(timeout):
        nonlocal clock
        clock += timeout
        return cancel.is_set()

    monkeypatch.setattr(movej, "time", SimpleNamespace(monotonic=lambda: clock))
    monkeypatch.setattr(cancel, "wait", wait)

    def execute(bus, method="s_curve", confirm=None, feedback=lambda *_: None, goal=(15, 10, 0, -5, 1)):
        return execute_movej(bus, config, planner, np.deg2rad(goal),
                             method, cancel, confirm, feedback)

    return execute, cancel


def test_movel_tracks_xyz_on_bus(run, config):
    execute, _ = run
    bus = FakeBus()
    goal = (8, 0, 0, 0, 10)
    assert execute(bus, method=movej.MOVEL, goal=goal)
    robot = SO101PinocchioModel(URDF_PATH)
    origin = robot.forward_kinematics(np.zeros(5))["position"]
    target = robot.forward_kinematics(np.deg2rad(goal))["position"]
    path = np.array([robot.forward_kinematics(config.decode(raw))["position"]
                     for raw in bus.writes])
    direction = (target - origin) / np.linalg.norm(target - origin)
    assert np.max(np.linalg.norm(np.cross(path - origin, direction), axis=1)) < 0.001
    assert np.linalg.norm(path[-1] - target) < 0.001


def test_movel_pose_on_bus(run, config):
    execute, _ = run
    bus = FakeBus()
    goal = (0, 0, 0, 0, 8)
    assert execute(bus, method=movej.MOVEL_POSE, goal=goal)
    robot = SO101PinocchioModel(URDF_PATH)
    target = robot.forward_kinematics(np.deg2rad(goal))
    actual = robot.forward_kinematics(config.decode(bus.writes[-1]))
    assert np.linalg.norm(actual["position"] - target["position"]) < 0.001
    assert np.linalg.norm(actual["rotation"] - target["rotation"]) < 0.005


@pytest.mark.parametrize("method, solver", [(movej.MOVEL, "movel"), (movej.MOVEL_POSE, "movel_pose")])
def test_movel_failed_ik_never_enables_bus(run, monkeypatch, method, solver):
    execute, _ = run
    bus = FakeBus()

    def fail_ik(*args, **kwargs):
        raise RuntimeError("IK failed")

    monkeypatch.setattr(SO101MotionPlanner, solver, fail_ik)
    with pytest.raises(RuntimeError, match="IK failed"):
        execute(bus, method=method)
    assert not bus.writes
    assert not bus.registers["Torque_Enable"].any()


@pytest.mark.parametrize("method", ["cubic", "quintic", "trapezoidal", "s_curve"])
def test_execute(run, config, method):
    bus = FakeBus()
    execute, _ = run
    assert execute(bus, method)
    assert len(bus.writes) > 5
    assert bus.writes[-1][1] < 2048
    np.testing.assert_allclose(np.rad2deg(config.decode(bus.writes[-1])),
                               [15, 10, 0, -5, 1], atol=0.045)


def test_uncalibrated_and_out_of_range(config):
    with pytest.raises(ValueError):
        ArmConfig.load(PROJECT_ROOT / "config/movej.example.json")
    for angle in (150, 360, np.nan):
        with pytest.raises(ValueError):
            config.encode(np.deg2rad([angle, 0, 0, 0, 0]))


def test_no_write_before_confirmation_and_checks(run):
    bus = FakeBus()
    execute, _ = run
    assert not execute(bus, confirm=lambda *_: False)
    bus.registers["Operating_Mode"][0] = 1
    with pytest.raises(RuntimeError):
        execute(bus)
    bus.registers["Operating_Mode"][0] = 0
    bus.registers["Max_Position_Limit"][0] = 2100
    with pytest.raises(ValueError):
        execute(bus)
    assert not bus.writes


def test_changed_start_aborts(run):
    bus = FakeBus()
    execute, _ = run

    def move_during_confirmation(*args):
        bus.registers["Present_Position"][0] += 40
        return True

    with pytest.raises(RuntimeError, match="起点"):
        execute(bus, confirm=move_during_confirmation)
    assert not bus.writes


def test_cancel_holds_feedback(run):
    bus = FakeBus()
    execute, cancel = run
    assert not execute(bus, feedback=lambda *_: cancel.set())
    assert len(bus.writes) == 2
    np.testing.assert_array_equal(bus.writes[-1], bus.writes[-2])


def test_stalled_motor_aborts(run):
    bus = FakeBus()
    bus.stalled = True
    execute, _ = run
    with pytest.raises(RuntimeError, match="等待舵机超时.*J1"):
        execute(bus)
    np.testing.assert_array_equal(bus.writes[-1], np.full(5, 2048))


@pytest.mark.parametrize("method", ["cubic", "quintic", "trapezoidal", "s_curve"])
def test_delayed_feedback_slows_trajectory(run, config, method, monkeypatch):
    execute, _ = run
    config.limits.velocity[:] = np.deg2rad(50)
    config.limits.acceleration[:] = np.deg2rad(100)
    config.limits.jerk[:] = np.deg2rad(500)
    bus = FakeBus()
    bus.stalled = True
    history = deque([bus.registers["Present_Position"]] * 8)
    original_read = bus.sync_read
    progress = []

    def delayed(name, motors, *, normalize):
        if name == "Present_Position" and bus.writes:
            history.append(bus.writes[-1])
            bus.registers[name] = history.popleft()
            bus.registers["Moving"] = (bus.registers[name] != bus.writes[-1]).astype(int)
        return original_read(name, motors, normalize=normalize)

    monkeypatch.setattr(bus, "sync_read", delayed)
    assert execute(bus, method, goal=[40, 0, 0, 0, 0],
                   feedback=lambda q, fraction: progress.append(fraction))
    assert np.any(np.diff([p for p in progress if p < 1]) == 0)
    assert np.max(np.abs(np.diff(np.array(bus.writes), axis=0))) <= 12
    assert abs(np.rad2deg(config.decode(bus.registers["Present_Position"])[0]) - 40) < .1


def test_arrival_compares_with_sent_counts(run, config, monkeypatch):
    execute, _ = run
    bus = FakeBus()
    goal = [0, -97.6, 0, 0, 0]
    final = config.encode(np.deg2rad(goal))
    write = bus.sync_write

    def offset(name, values, *, normalize):
        write(name, values, normalize=normalize)
        if np.array_equal(bus.writes[-1], final):
            # 11 counts = 0.967° from the command but 1.008° from the floating target.
            bus.registers["Present_Position"] = final - [0, 11, 0, 0, 0]

    monkeypatch.setattr(bus, "sync_write", offset)
    assert execute(bus, goal=goal)
    assert execute(bus, goal=[0, -93, 0, 0, 0])


@pytest.mark.parametrize("tolerance, counts, reached", [(1, 24, False), (2.5, 24, True), (2.5, 29, False)])
def test_stationary_elbow_error(run, config, monkeypatch, tolerance, counts, reached):
    execute, _ = run
    bus = FakeBus()
    goal = [0, 0, 27.8, 0, 0]
    config.goal_tolerance = np.deg2rad(tolerance)
    final = config.encode(np.deg2rad(goal))
    write = bus.sync_write

    def offset(name, values, *, normalize):
        write(name, values, normalize=normalize)
        if np.array_equal(bus.writes[-1], final):
            bus.registers["Present_Position"] = final + [0, 0, counts, 0, 0]

    monkeypatch.setattr(bus, "sync_write", offset)
    if reached:
        assert execute(bus, goal=goal)
        assert execute(bus, goal=[0, 0, 17.3, 0, 0])
        return
    with pytest.raises(RuntimeError, match=r"到位超时.*五轴已停.*J3.*27\.77°") as exc:
        execute(bus, goal=goal)
    if counts == 24:
        assert "29.88°，偏差 2.11°" in str(exc.value)
    np.testing.assert_array_equal(bus.writes[-1], bus.registers["Present_Position"])


def test_slow_settling_before_next_waypoint(run):
    execute, _ = run
    bus = FakeBus()
    samples = 0

    def settle(q, fraction):
        nonlocal samples
        if fraction == 1:
            samples += 1
            bus.registers["Moving"][1] = int(samples < 115)

    assert execute(bus, feedback=settle)
    assert samples >= 115
    assert execute(bus, goal=[10, 5, 0, 0, 0])


def test_moving_flag_timeout_identifies_axis(run):
    bus = FakeBus()
    execute, _ = run

    def moving(q, fraction):
        if fraction == 1:
            bus.registers["Moving"][3] = 1

    with pytest.raises(RuntimeError, match="到位超时.*Moving.*J4"):
        execute(bus, feedback=moving)
    np.testing.assert_array_equal(bus.writes[-1], bus.registers["Present_Position"])


def test_actual_error_still_stops(run):
    bus = FakeBus()
    execute, _ = run

    def disturbance(q, fraction):
        bus.stalled = True
        bus.registers["Present_Position"] = np.array([2048, 2048, 2150, 2048, 2048])

    with pytest.raises(RuntimeError, match="超过 5°.*J3"):
        execute(bus, feedback=disturbance)
    np.testing.assert_array_equal(bus.writes[-1], bus.registers["Present_Position"])


def test_lost_connection_does_not_continue(run, monkeypatch):
    bus = FakeBus()
    execute, _ = run

    def disconnect(*args):
        raise ConnectionError("disconnected")

    def lose_feedback(q, fraction):
        monkeypatch.setattr(bus, "sync_read", disconnect)

    with pytest.raises(RuntimeError, match="无法确认保持位置"):
        execute(bus, feedback=lose_feedback)
    # 预置保持位置和第一步后，下一周期读反馈失败，禁止发送第二步。
    assert len(bus.writes) == 2
