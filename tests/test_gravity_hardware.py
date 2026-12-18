"""Stage 12/13 · 相机版 MuJoCo 模型、位置环和模拟串口。"""

from contextlib import nullcontext
import json
import sys
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from config.robot_config import ARM_JOINT_NAMES, SO101_MODEL_DIR
from scripts import stage12_gravity_comp as stage
from scripts import stage13_admittance as adm
from scripts import stage14_impedance as imp
from so101.hardware import sts3215
from so101.hardware.sts3215 import SOFT_PD, read_counts, read_position_state, temporary_soft_gains


def test_camera_gravity_matches_scene():
    model = mujoco.MjModel.from_xml_path(str(SO101_MODEL_DIR / "scene_gravity_comp.xml"))
    data = mujoco.MjData(model)
    dynamics = stage.SO101Dynamics(stage.SO101PinocchioModel(stage.CAMERA_URDF_PATH))
    for angles in ([0] * 5, [0, -20, 40, -20, 0], [10, -30, 20, 15, 45]):
        q = np.deg2rad(angles)
        for name, value in zip(ARM_JOINT_NAMES, q):
            data.joint(name).qpos[0] = value
        mujoco.mj_forward(model, data)
        expected = [data.qfrc_bias[model.joint(name).dofadr[0]] for name in ARM_JOINT_NAMES]
        np.testing.assert_allclose(stage.calculate(dynamics, q), expected, atol=1e-5)


@pytest.fixture
def config(tmp_path, monkeypatch):
    folder = tmp_path / "config/local"
    folder.mkdir(parents=True)
    (folder / "movej.json").write_text(json.dumps({
        "port": "FAKE", "motor_ids": [1, 2, 3, 4, 5],
        "reference_counts": [2048] * 5, "reference_deg": [0] * 5,
        "signs": [1, -1, 1, 1, 1], "min_counts": [500] * 5, "max_counts": [3500] * 5,
        "velocity_deg_s": [20] * 5, "acceleration_deg_s2": [50] * 5, "jerk_deg_s3": [200] * 5,
    }))
    monkeypatch.setattr(stage, "ROOT", tmp_path)
    return stage.ArmConfig.load(folder / "movej.json")


def test_admittance_rate_overrides(config, tmp_path):
    path = tmp_path / "config/local/movej.json"
    load = adm.ArmConfig.load
    legacy = load(path, rate_prefix="admittance_")
    np.testing.assert_allclose(legacy.limits.velocity, config.limits.velocity)
    data = json.loads(path.read_text())
    data.update(admittance_velocity_deg_s=[40]*5, admittance_acceleration_deg_s2=[120]*5)
    path.write_text(json.dumps(data))
    limits = load(path, rate_prefix="admittance_").limits
    np.testing.assert_allclose(np.rad2deg(limits.velocity), 40)
    np.testing.assert_allclose(np.rad2deg(limits.acceleration), 120)
    np.testing.assert_allclose(load(path).limits.velocity, config.limits.velocity)
    np.testing.assert_allclose(load(path).limits.acceleration, config.limits.acceleration)
    assert adm.arguments([]).speed_mm_s == 120
    assert adm.arguments(["--speed-mm-s", "200"]).speed_mm_s == 200
    with pytest.raises(SystemExit):
        adm.arguments(["--speed-mm-s", "201"])


def test_read_only_once(config, monkeypatch, capsys):

    class ReadOnly:
        def reset_input_buffer(self):
            pass

        def write(self, request):
            assert request[:2] == b"\xff\xff" and request[3:5] == bytes([4, 2])
            assert sum(request[2:]) % 256 == 255
            motor, address, count = request[2], request[5], request[6]
            data = {0: [3, 7, 0, 9, 3, motor], 33: [0], 40: [0],
                    56: [0, 9 if motor == 2 else 8]}[address]
            assert len(data) == count
            body = bytes([motor, count + 2, 0, *data])
            self.reply = b"\xff\xff" + body + bytes([255 - sum(body) % 256])
            return len(request)

        def read(self, n):
            assert n == len(self.reply)
            return self.reply

    serial = SimpleNamespace(Serial=lambda *a, **kw: nullcontext(ReadOnly()))
    monkeypatch.setitem(sys.modules, "serial", serial)
    stage.main(["--once"])
    output = capsys.readouterr().out
    assert output.count("firmware=3.7") == 5
    assert "-22.50" in output and "g(q)" in output


def test_offline_never_opens_serial(monkeypatch):
    monkeypatch.setitem(sys.modules, "serial", None)
    stage.main(["--offline-deg", "0", "-20", "40", "-20", "0"])
    with pytest.raises(ValueError):
        stage.main(["--offline-deg", "0", "200", "0", "0", "0"])


@pytest.mark.parametrize("reply", [b"", bytes.fromhex("FF FF 01 04 00 00 08 00"),
                                   bytes.fromhex("FF FF 02 04 00 00 08 F1")])
def test_reject_bad_response(reply):
    port = SimpleNamespace(write=len, read=lambda n: reply)
    with pytest.raises(OSError):
        read_counts(port, 1)


@pytest.mark.parametrize("actual_k", [10, 16, 30, 100])
def test_drag_release_without_creep(actual_k):
    # 模拟不同刚度和恒定重力下的位置环，只有 1 秒施加手动位移。
    q = np.zeros(5)
    gravity = np.array([0, 0, -0.5, 0, 0])
    goal = gravity / actual_k
    controller = stage.GravityAssist(q, goal, np.ones(5), [16]*5, 0.6,
                                     np.deg2rad(2), np.deg2rad(0.8))
    for i in range(275):
        if 80 <= i < 130:
            q[2] += np.deg2rad(0.15)
        else:
            q += 0.32 * (goal - gravity / actual_k - q)
        goal = controller.step(q, gravity, 0.02)
        if i == 129:
            release = q.copy()
        if i == 180:
            settled = q.copy()
    assert not controller.dragging.any()
    assert np.rad2deg(q[2]) > 4
    np.testing.assert_allclose(q, release, atol=np.deg2rad(1.5))
    np.testing.assert_allclose(q, settled, atol=1e-6)


def test_qp_speed_and_joint_limits(config, monkeypatch):
    from scripts import stage15_qp_velocity as qp
    robot = qp.SO101PinocchioModel(qp.CAMERA_URDF_PATH)
    q = np.zeros(5)
    config.limits.velocity[:] = np.deg2rad([20, 25, 30, 30, 30])
    tracker = qp.Tracker(robot, config, q.copy(), robot.upper_limits, q, config.encode(q))
    np.testing.assert_allclose(np.rad2deg(tracker.vmax), [20, 25, 25, 25, 25])
    path = qp.MotionReference(robot, q, [(1, np.deg2rad([20, 0, 0, 0, 0]))],
                              "cubic", config.limits, q, robot.upper_limits)
    xyz = np.array([tracker.position(p) for p in path.q])
    speed = np.linalg.norm(np.diff(xyz, axis=0), axis=1) / np.diff(path.t)
    assert np.max(speed) == pytest.approx(.050)
    monkeypatch.setattr(qp, "desired_cartesian_trajectory", lambda t, x: (x, np.ones(3)))
    solve = qp.solve_velocity_qp

    def inspect(**kwargs):
        assert kwargs["joint_margin"] == 0
        assert np.linalg.norm(kwargs["desired_velocity"]) == pytest.approx(.060)
        return solve(**kwargs)

    monkeypatch.setattr(qp, "solve_velocity_qp", inspect)
    tracker.step(q, 0., qp.PERIOD)


@pytest.mark.parametrize("active", [False, True])
def test_qp_serial_loop(config, monkeypatch, active):
    from scripts import stage15_qp_velocity as qp
    port = PositionPort()
    port.enabled = 1
    port.goals = port.positions.copy()
    clock = SimpleNamespace(now=0.)

    def tick(dt):
        clock.now += dt
        port.positions = port.goals.copy()

    monkeypatch.setattr(qp, "time", SimpleNamespace(perf_counter=lambda: clock.now, sleep=tick))
    robot = qp.SO101PinocchioModel(qp.CAMERA_URDF_PATH)
    initial = robot.forward_kinematics(config.decode(np.array(port.positions)))["position"].copy()
    qp.run(port, config, robot, 10., active)
    assert bool(port.writes) == active
    assert all(addr == 42 for addr, _ in port.writes)
    final = robot.forward_kinematics(config.decode(np.array(port.positions)))["position"]
    assert np.linalg.norm(final - initial) < .003


@pytest.mark.parametrize("method", [
    "s_curve", "trapezoidal", "cubic", "quintic", "movel_s_curve", "movel_full_pose_s_curve",
])
@pytest.mark.parametrize("controller", ["qp", "mpc"])
def test_custom_sequence(config, method, monkeypatch, controller):
    from scripts import stage15_qp_velocity as qp
    from scripts.stage16_linear_mpc import MPCTracker
    port = PositionPort()
    port.enabled = 1
    port.goals = port.positions.copy()
    clock = SimpleNamespace(now=0.)

    def tick(dt):
        clock.now += dt
        port.positions = port.goals.copy()

    monkeypatch.setattr(qp, "time", SimpleNamespace(perf_counter=lambda: clock.now, sleep=tick))
    robot = qp.SO101PinocchioModel(qp.CAMERA_URDF_PATH)
    goal = np.deg2rad([3, -2, 2, 1, 3])
    seen = {}
    targets = [(2, goal), (5, np.zeros(5))]
    qp.run(port, config, robot, None, True, motion=(targets, method),
           tracker_type=MPCTracker if controller == "mpc" else qp.Tracker,
           feedback=lambda q, fraction, number: seen.update({number: q.copy()}))
    assert list(seen) == [2, 5]
    for number, target in targets:
        x = robot.forward_kinematics(seen[number])["position"].copy()
        assert np.linalg.norm(x - robot.forward_kinematics(target)["position"]) < .003
    if method != "movel_s_curve":
        assert abs(seen[2][4] - goal[4]) < np.deg2rad(.5)


def test_mpc_preview_holds_final_pose_and_respects_command_limit(config):
    from scripts import stage15_qp_velocity as qp
    from scripts.stage16_linear_mpc import MPCTracker, HORIZON
    robot = qp.SO101PinocchioModel(qp.CAMERA_URDF_PATH)
    tracker = MPCTracker(robot, None, -np.ones(5), np.ones(5), np.zeros(5), None,
                         limits=config.limits)
    path = SimpleNamespace(t=np.array([0., .04]), q=np.array([np.zeros(5), np.full(5, .01)]))
    poses, rates = tracker.horizon(path, 0.)
    assert poses.shape == (HORIZON + 1, 5)
    np.testing.assert_allclose(poses[2:], .01)
    np.testing.assert_allclose(rates[2:], 0.)
    result = tracker.mpc.solve(np.zeros(5), poses[1:], rates, np.zeros(5),
                               command_position=np.ones(5))
    assert np.max(result.predicted_q) < 1e-4


@pytest.mark.parametrize("fault", ["cancel", "solver", "timeout"])
def test_mpc_stop(config, monkeypatch, fault):
    from threading import Event
    from scripts import stage15_qp_velocity as qp
    from scripts.stage16_linear_mpc import MPCTracker
    robot = qp.SO101PinocchioModel(qp.CAMERA_URDF_PATH)
    port = PositionPort()
    port.enabled = 1
    port.goals = port.positions.copy()
    stop = Event()
    if fault == "cancel":
        stop.set()
    elif fault == "solver":
        def fail(*args):
            raise RuntimeError("MPC failed")
        monkeypatch.setattr(MPCTracker, "step", fail)
    else:
        clock = SimpleNamespace(now=0.)
        monkeypatch.setattr(qp, "time", SimpleNamespace(
            perf_counter=lambda: clock.now, sleep=lambda _: setattr(clock, "now", .05)))
    with pytest.raises(RuntimeError, match="已停止|MPC failed|反馈周期"):
        qp.run(port, config, robot, None, True, cancel=stop, tracker_type=MPCTracker,
               motion=([(1, np.deg2rad([3, 0, 0, 0, 0]))], "quintic"))
    assert not port.writes


@pytest.mark.parametrize("fault", ["limit", "solver"])
def test_qp_preflight_no_writes(config, monkeypatch, fault):
    from scripts import stage15_qp_velocity as qp
    port = PositionPort()
    robot = qp.SO101PinocchioModel(qp.CAMERA_URDF_PATH)
    if fault == "limit":
        port.positions[0] = 1023  # One count below the hardware limit.
    else:
        def fail(**kwargs):
            raise RuntimeError("QP failed")
        monkeypatch.setattr(qp, "solve_velocity_qp", fail)
    with pytest.raises((ValueError, RuntimeError), match="限位|QP failed"):
        qp.run(port, config, robot, 1., True)
    assert not port.writes


class PositionPort:
    def __init__(self):
        self.enabled = 0
        self.damping = False
        self.speed = [0]*5
        self.phase = [4]*5
        self.events = []
        self.goals = [2500]*5
        self.positions = [2048]*5
        self.writes = []
        self.status = 0
        self.gains = [(16, 32, 0)]*5
        self.locks = [1]*5

    def reset_input_buffer(self):
        self.reply = b""

    def write(self, packet):
        assert packet[:2] == b"\xff\xff"
        assert packet[3] == len(packet) - 4 and sum(packet[2:]) % 256 == 255
        motor = packet[2]
        op, address, size = packet[4:7]
        if op == 2:
            if address == 9:
                data = bytes([0, 4, 0, 12])
            elif address == 18:
                data = bytes([self.phase[motor-1]])
            elif address == 48:
                data = (1000).to_bytes(2, "little")
            elif address == 55:
                data = bytes([self.locks[motor-1]])
            elif address == 21:
                data = bytes(self.gains[motor-1])
            else:
                assert (address, size) == (33, 34)
                data = bytearray(size)
                data[7] = 2 if self.damping and motor == 1 else self.enabled
                data[9:11] = self.goals[motor-1].to_bytes(2, "little")
                data[23:25] = self.positions[motor-1].to_bytes(2, "little")
                data[25:27] = self.speed[motor-1].to_bytes(2, "little")
                data[32] = self.status
            body = bytes([motor, size+2, 0]) + data
            self.reply = b"\xff\xff" + body + bytes([~sum(body) & 255])
        else:
            assert (motor, op) == (254, 131)
            ids = list(packet[7:-1:size+1])
            values = [int.from_bytes(packet[i:i+size], "little")
                      for i in range(8, len(packet)-1, size+1)]
            self.events.append((address, ids, values))
            if address == 21:
                assert size == 2
                for i, value in zip(ids, values, strict=True):
                    assert self.locks[i-1] == 1
                    self.gains[i-1] = (value & 255, value >> 8, self.gains[i-1][2])
            elif address == 42:
                assert size == 2
                assert ids in ([1], [2, 3, 4, 5]) if self.damping else ids == [1, 2, 3, 4, 5]
                for index, value in zip(ids, values, strict=True):
                    self.goals[index-1] = value
            elif ids == [1]:
                assert (address, size) == (40, 1) and values in ([1], [2])
                self.damping = values == [2]
            else:
                assert ids == [1, 2, 3, 4, 5]
                assert (address, size) == (40, 1) and values == [1]*5
                assert self.goals == [2048]*5
                self.enabled = 1
            self.writes.append((address, values))
        return len(packet)

    def read(self, n):
        assert len(self.reply) == n
        return self.reply


def test_run_with_mock_servos(config, monkeypatch):
    port = PositionPort()
    clock = SimpleNamespace(now=0.0)
    clock.perf_counter = lambda: clock.now
    clock.sleep = lambda dt: setattr(clock, "now", clock.now + dt)
    monkeypatch.setattr(stage, "time", clock)
    dynamics = stage.SO101Dynamics(stage.SO101PinocchioModel(stage.CAMERA_URDF_PATH))
    args = SimpleNamespace(seconds=1.6, gain=0.6, stiffness=[16]*5, max_offset=2, deadband=0.8)
    stage.run_assist(port, config, dynamics, args)
    assert [a for a, _ in port.writes[:2]] == [42, 40]
    assert port.goals[1] > 2048 and port.goals[2] < 2048  # J2 的编码器方向相反
    assert np.abs(config.decode(np.array(port.goals))).max() <= np.deg2rad(2.05)
    assert port.enabled == 1
    port.status = 1
    with pytest.raises(RuntimeError, match="报警"):
        read_position_state(port, 1)


def test_invalid_gain_and_watchdog():
    q = np.zeros(5)
    with pytest.raises(ValueError):
        stage.GravityAssist(q, q, np.ones(5), [0]*5, 0.6, 0.03, 0.01)
    control = stage.GravityAssist(q, q, np.ones(5), [16]*5, 0.6, 0.03, 0.01)
    with pytest.raises(RuntimeError, match="超时"):
        control.step(q, q, 0.11)


def test_compensation_changes_with_load_without_integrating():
    q = np.zeros(5)
    control = stage.GravityAssist(q, q, np.ones(5), [16]*5, 0.6, 0.03, 0.01)
    for _ in range(70):
        control.step(q, q, 0.02)
    gravity = np.array([0, -0.4, 1.2, 0, 0])
    for _ in range(120):
        goal = control.step(q, gravity, 0.02)
    np.testing.assert_allclose(goal, [0, -0.015, 0.03, 0, 0])


def test_interrupt_on_wrong_target_or_lost_enable(config):
    port = PositionPort()
    q = np.zeros(5)
    expected = np.full(5, 2048)
    with pytest.raises(RuntimeError, match="使能"):
        stage.snapshot(port, config, q - 1, q + 1, expected)
    port.enabled = 1
    with pytest.raises(RuntimeError, match="回读"):
        stage.snapshot(port, config, q - 1, q + 1, expected)
    assert not port.writes


@pytest.mark.parametrize("active", [False, True])
def test_admittance_serial_loop(config, monkeypatch, active):
    port = PositionPort()
    port.enabled = 1
    port.goals = port.positions.copy()
    clock = SimpleNamespace(now=0.0)

    def tick(dt):
        clock.now += dt
        port.positions = port.goals.copy()
        # 手推位移分 50 ms 加载和卸载，避免 10 ms 内跳变 14 个计数。
        push = np.clip(min(clock.now - 1.0, 1.45 - clock.now) / 0.05, 0, 1)
        port.positions[0] += round(14 * float(push))

    monkeypatch.setattr(adm, "time", SimpleNamespace(perf_counter=lambda: clock.now, sleep=tick))
    dynamics = adm.SO101Dynamics(adm.SO101PinocchioModel(adm.CAMERA_URDF_PATH))
    options = ["--seconds", "2"]
    if active:
        options.append("--run")
    adm.run(port, config, dynamics, adm.arguments(options))
    if active:
        assert port.goals[0] > 2048
        assert all(addr == 42 for addr, _ in port.writes)
    else:
        assert not port.writes


def test_admittance_rejects_moving_zero(config, monkeypatch):
    port = PositionPort()
    port.enabled = 1
    port.goals = port.positions.copy()

    def tick(dt):
        port.positions[0] = 4102 - port.positions[0]

    monkeypatch.setattr(adm, "time", SimpleNamespace(sleep=tick))
    dynamics = adm.SO101Dynamics(adm.SO101PinocchioModel(adm.CAMERA_URDF_PATH))
    with pytest.raises(RuntimeError, match="波动"):
        adm.run(port, config, dynamics, adm.arguments(["--run"]))
    assert not port.writes


@pytest.mark.parametrize("interrupt", [False, True])
@pytest.mark.parametrize("j1_only", [False, True])
def test_soft_servos_restore_on_exit(config, monkeypatch, interrupt, j1_only):
    port = PositionPort()
    port.enabled = 1
    port.goals = port.positions.copy()
    clock = SimpleNamespace(now=0.0)

    def tick(dt):
        expected = [(p, d, 0) for p, d in SOFT_PD]
        if j1_only:
            expected[1:] = [(16, 32, 0)] * 4
        assert port.gains == expected
        if interrupt:
            raise KeyboardInterrupt
        clock.now += dt

    monkeypatch.setattr(adm, "time", SimpleNamespace(perf_counter=lambda: clock.now, sleep=tick))
    dynamics = adm.SO101Dynamics(adm.SO101PinocchioModel(adm.CAMERA_URDF_PATH))
    args = adm.arguments(["--run", "--soft-j1" if j1_only else "--soft-servos", "--seconds", "0.1"])
    with pytest.raises(KeyboardInterrupt) if interrupt else nullcontext():
        adm.run(port, config, dynamics, args)
    assert port.gains == [(16, 32, 0)] * 5
    assert all(addr == 21 for addr, _ in port.writes)
    if j1_only:
        assert all(len(values) == 1 for _, values in port.writes)


def test_gain_change_refused_without_lock_or_with_custom_pid(config):
    for fault in ("unlock", "custom"):
        port = PositionPort()
        if fault == "unlock":
            port.locks[2] = 0
        else:
            port.gains[4] = (14, 30, 1)
        with pytest.raises(RuntimeError), temporary_soft_gains(port, config.ids):
            pytest.fail("unexpected gain change")
        assert not port.writes


def test_restore_other_motors_if_one_loses_lock(config):
    port = PositionPort()
    with pytest.raises(RuntimeError, match="ID=3"), temporary_soft_gains(port, config.ids):
        port.locks[2] = 0
    for i, gain in enumerate(port.gains):
        assert gain == ((*SOFT_PD[2], 0) if i == 2 else (16, 32, 0))


def test_readonly_rejects_soft_servos():
    with pytest.raises(SystemExit):
        adm.arguments(["--soft-servos"])
    with pytest.raises(SystemExit):
        adm.arguments(["--soft-j1"])
    with pytest.raises(SystemExit):
        adm.arguments(["--run", "--soft-j1", "--soft-servos"])


def test_damping_cli_and_velocity_limits():
    for options in (["--j1-damping"], ["--run", "--j1-damping", "--soft-j1"],
                    ["--run", "--j1-damping", "--soft-servos"], ["--velocity-gain", "nan"],
                    ["--velocity-gain", "0.36"], ["--velocity-gain", "-1"]):
        with pytest.raises(SystemExit):
            adm.arguments(options)


@pytest.mark.parametrize("active", [False, True])
@pytest.mark.parametrize("profile", ["xyz", "joint"])
def test_impedance_serial_loop(config, monkeypatch, active, profile):
    port = PositionPort()
    port.enabled = 1
    port.goals = port.positions.copy()
    clock = SimpleNamespace(now=0.)

    def tick(dt):
        clock.now += dt
        port.positions[0] = 2048 + int(np.clip((clock.now - 1) * 80, 0, 12))

    monkeypatch.setattr(imp, "time", SimpleNamespace(perf_counter=lambda: clock.now, sleep=tick))
    args = imp.arguments(["--profile", profile, "--seconds", "0.8"] + (["--run"] if active else []))
    dynamics = imp.SO101Dynamics(imp.SO101PinocchioModel(imp.CAMERA_URDF_PATH))
    imp.run(port, config, dynamics, args)
    if active:
        assert 2048 < port.goals[0] < port.positions[0]
        assert all(addr == 42 for addr, _ in port.writes)
    else:
        assert not port.writes


def test_impedance_invalid_gains_before_enable(config):
    port = PositionPort()
    dynamics = imp.SO101Dynamics(imp.SO101PinocchioModel(imp.CAMERA_URDF_PATH))
    args = imp.arguments(["--run", "--stiffness", "40", "nan", "50"])
    with pytest.raises(ValueError):
        imp.run(port, config, dynamics, args)
    assert not port.writes


def test_signed_speed_and_units():
    port = PositionPort()
    port.phase[0] = 0
    port.speed[:2] = [1, 0x8000 | 50]
    speeds = [read_position_state(port, i).speed_raw * sts3215.speed_unit_deg_s(port, i)
              for i in (1, 2)]
    np.testing.assert_allclose(speeds, [4.392, -4.38])
    assert not port.writes


@pytest.mark.parametrize("interrupt", [False, True])
def test_hybrid_loop_realigns_base_only_on_exit(config, monkeypatch, interrupt):
    port = PositionPort()
    port.enabled = 1
    port.goals = port.positions.copy()
    clock = SimpleNamespace(now=0.0)
    frames = 0

    def tick(dt):
        nonlocal frames
        clock.now += dt
        if port.damping:
            frames += 1
            port.positions[0] += 3 if frames <= 30 else 0
            port.positions[1:] = port.goals[1:]
            if 32 <= frames <= 40:
                port.positions[4] += 4
            if interrupt and frames == 45:
                raise KeyboardInterrupt

    monkeypatch.setattr(adm, "time", SimpleNamespace(perf_counter=lambda: clock.now, sleep=tick))
    monkeypatch.setattr(sts3215, "time", SimpleNamespace(sleep=lambda dt: None))
    dynamics = adm.SO101Dynamics(adm.SO101PinocchioModel(adm.CAMERA_URDF_PATH))
    args = adm.arguments(["--run", "--seconds", "0.6", "--j1-damping"])
    with pytest.raises(KeyboardInterrupt) if interrupt else nullcontext():
        adm.run(port, config, dynamics, args)
    assert port.events[0] == (40, [1], [2])
    assert port.events[1:-2]
    assert all(a == 42 and ids == [2, 3, 4, 5] for a, ids, _ in port.events[1:-2])
    assert port.events[-2:] == [(42, [1], [2138]), (40, [1], [1])]
    assert not port.damping


@pytest.mark.parametrize("fault", ["speed", "goal", "bounds", "lost"])
def test_damping_never_enables_on_failed_alignment(monkeypatch, fault):
    port = PositionPort()
    port.enabled = 1
    port.goals = port.positions.copy()
    monkeypatch.setattr(sts3215, "time", SimpleNamespace(sleep=lambda dt: None))
    with pytest.raises(RuntimeError, match="未确认恢复"):
        with sts3215.temporary_base_damping(port, 1, 1024, 3072):
            port.positions[0] = 2200
            if fault == "speed":
                port.speed[0] = 50
            elif fault == "goal":
                monkeypatch.setattr(sts3215, "write_goals", lambda *args: None)
            elif fault == "lost":
                port.damping = False
                port.enabled = 0
            else:
                port.positions[0] = 3200
    assert port.events == [(40, [1], [2])]


def test_damping_does_not_exempt_other_joints(config):
    port = PositionPort()
    port.enabled = 1
    port.damping = True
    port.goals = port.positions.copy()
    expected = np.array(port.goals)
    lower, upper = np.full(5, -1.), np.ones(5)
    port.positions[0] += 100
    with pytest.raises(RuntimeError):
        adm.snapshot(port, config, lower, upper, expected)
    port.positions[1] += 100
    with pytest.raises(RuntimeError, match="5°"):
        adm.snapshot(port, config, lower, upper, expected, j1_damping=True)
