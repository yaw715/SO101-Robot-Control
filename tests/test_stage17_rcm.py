"""Offline fixed-tip tests. No physical port is opened."""
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import stage17_rcm as stage
from so101.control.rcm import geometry, plan_cycle, tip_position
from so101.hardware.movej import MotionLimits
from test_gravity_hardware import PositionPort


@pytest.fixture
def robot():
    return stage.SO101PinocchioModel(stage.CAMERA_URDF_PATH)


@pytest.fixture
def arm():
    limits = MotionLimits(*(np.full(5, np.deg2rad(v)) for v in (25., 50., 250.)))
    return stage.ArmConfig("FAKE", list(range(1, 6)), np.full(5, 2048), np.zeros(5),
                           np.array([1, -1, 1, 1, 1]), np.full(5, 500), np.full(5, 3500), limits)


@pytest.mark.parametrize("tip", [0., 50.])
def test_fixed_point_and_direction(robot, arm, tip):
    start = np.deg2rad([0, -30, 40, 10, 0])
    plan = plan_cycle(robot, start, robot.lower_limits, robot.upper_limits,
                      arm.limits, seconds=2., tip_mm=tip)
    assert plan.period > 2.
    np.testing.assert_allclose(plan.q[[0, -1]], [start, start])
    axes = []
    for q, target in zip(plan.q, plan.angles, strict=True):
        point, angles, _, _ = geometry(robot, q, plan.tip)
        assert np.linalg.norm(point - plan.center) < 1e-7
        np.testing.assert_allclose(angles, target, atol=1e-7)
        axes.append(robot.forward_kinematics(q)["rotation"][:, 2].copy())
    # Recover the plane of the actual tool directions and measure the winding.
    axes = np.array(axes)
    normal = np.linalg.svd(axes - axes.mean(axis=0), full_matrices=False)[2][-1]
    normal *= np.sign(normal @ axes[0])
    np.testing.assert_allclose(axes @ normal, np.cos(np.deg2rad(.6)), atol=1e-8, rtol=0)
    first = axes[0] - normal * (normal @ axes[0])
    phase = np.unwrap(np.arctan2(axes @ np.cross(normal, first), axes @ first))
    assert np.min(np.diff(phase)) >= -1e-6
    assert phase[-1] - phase[0] == pytest.approx(2*np.pi)
    assert np.ptp(plan.q[:, 2]) > .01 and np.ptp(plan.q[:, 3]) > .01
    v = np.diff(plan.q, axis=0)*(len(plan.q)-1)/plan.period
    assert np.all(abs(v) <= arm.limits.velocity + 1e-8)
    a = (v - np.roll(v, 1, axis=0))*(len(plan.q)-1)/plan.period
    assert np.all(abs(a) <= arm.limits.acceleration + 1e-8)


@pytest.mark.parametrize("length", [0., 40.])
def test_link_motion(robot, arm, length):
    seed = stage.orbit_start(robot, length)
    plan = plan_cycle(robot, seed, robot.lower_limits, robot.upper_limits,
                      arm.limits, cone_deg=6., tip_mm=length)
    elbow, wrist, span = stage.linkage_spans(robot, plan)
    assert elbow > 30 and wrist > 30
    assert min(span[0], span[2], span[3]) > 20 and span[4] < .1
    for q in plan.q:
        assert np.linalg.norm(tip_position(robot, q, plan.tip) - plan.center) < 1e-7


@pytest.mark.parametrize("mode", ["preview", "active", "drift", "limit", "stop", "roll"])
def test_bus(robot, arm, monkeypatch, mode):
    port = PositionPort()
    port.enabled = 1
    if mode in ("active", "drift"):
        port.positions = arm.encode(stage.orbit_start(robot)).tolist()
    initial = np.array(port.positions)
    port.goals = port.positions.copy()
    clock = SimpleNamespace(now=0.)
    def tick(dt):
        clock.now += dt
        port.positions = port.goals.copy()
        if mode == "drift":
            port.positions[2] += 20

    monkeypatch.setattr(stage, "time", SimpleNamespace(perf_counter=lambda: clock.now, sleep=tick))
    if mode == "limit":
        arm.upper[4] = 2050
    def check():
        if mode == "stop":
            raise RuntimeError("cancel")
    errors = []
    def emit(key, data):
        if key == "pose":
            errors.append(data[2])
    def execute():
        options = {"cone_deg": 6.} if mode in ("active", "drift") else {}
        stage.execute(port, arm, robot, options, 1, mode != "preview", check, emit)
    if mode in ("limit", "stop", "roll"):
        with pytest.raises((ValueError, RuntimeError), match="超限|cancel|J5 腕转"):
            execute()
    else:
        execute()
    if mode == "drift":
        assert max(errors) > .003 and port.writes
    elif mode == "active":
        assert port.writes and all(address == 42 for address, _ in port.writes)
        assert max(errors) < .001
        assert np.max(np.abs(np.array(port.positions) - initial)) <= 1
    else:
        assert not port.writes


@pytest.mark.parametrize("stop", [True, False])
def test_approach(robot, arm, monkeypatch, stop):
    from threading import Event
    from so101.hardware import movej
    from test_movej_hardware import FakeBus
    bus, cancel = FakeBus(), Event()
    clock = SimpleNamespace(now=0.)
    def wait(dt):
        clock.now += dt
        return cancel.is_set()
    def emit(kind, data):
        assert kind == "approach"
        if stop and data[1] > .25:
            cancel.set()
    monkeypatch.setattr(movej, "time", SimpleNamespace(monotonic=lambda: clock.now))
    monkeypatch.setattr(cancel, "wait", wait)
    assert stage.move_to_start(bus, arm, robot, 40, cancel, emit) == (not stop)
    goal = arm.encode(stage.orbit_start(robot, 40))
    assert np.array_equal(bus.writes[-1], goal) == (not stop)


@pytest.mark.parametrize("counts, reached", [(5, True), (6, False)])
def test_stage17_approach_tolerance(robot, arm, monkeypatch, counts, reached):
    from threading import Event
    from so101.hardware import movej
    from test_movej_hardware import FakeBus

    arm.goal_tolerance = np.deg2rad(2.5)
    bus, cancel = FakeBus(), Event()
    goal = arm.encode(stage.orbit_start(robot))
    write = bus.sync_write
    clock = SimpleNamespace(now=0.)

    def wait(dt):
        clock.now += dt
        return False

    def offset(name, values, *, normalize):
        write(name, values, normalize=normalize)
        if np.array_equal(bus.writes[-1], goal):
            bus.registers["Present_Position"] = goal + [0, 0, counts, 0, 0]

    monkeypatch.setattr(movej, "time", SimpleNamespace(monotonic=lambda: clock.now))
    monkeypatch.setattr(cancel, "wait", wait)
    monkeypatch.setattr(bus, "sync_write", offset)
    if reached:
        assert stage.move_to_start(bus, arm, robot, 0, cancel, lambda *_: None)
    else:
        with pytest.raises(RuntimeError, match=r"到位超时.*容差 0\.5°.*J3"):
            stage.move_to_start(bus, arm, robot, 0, cancel, lambda *_: None)
    assert arm.goal_tolerance == np.deg2rad(2.5)
