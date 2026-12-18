from types import SimpleNamespace

import numpy as np
import pytest

from config.robot_config import CAMERA_URDF_PATH
from so101.control.arm_impedance import ArmImpedance
from so101.dynamics import SO101Dynamics
from so101.model.pinocchio_model import SO101PinocchioModel


@pytest.fixture
def arm(request):
    dynamics = SO101Dynamics(SO101PinocchioModel(CAMERA_URDF_PATH))
    q = np.deg2rad([0, -54, 25, 68, -90])
    limits = SimpleNamespace(velocity=np.deg2rad([25]*5), acceleration=np.deg2rad([50]*5))
    return ArmImpedance(dynamics, q, q, limits, profile=getattr(request, "param", "xyz"))


@pytest.mark.parametrize("arm", ["xyz", "joint"], indirect=True)
def test_initial_hold_and_guards(arm):
    sent = arm.q0 + arm.g0 / 16
    arm.reset(arm.q0, sent)
    np.testing.assert_allclose(arm.step(arm.q0, 0.01), sent)
    with pytest.raises(RuntimeError, match="超时"):
        arm.step(arm.q0, 0.11)


@pytest.mark.parametrize("angles", [[0, 0, 0, 0, 16], [0, 12, 12, 0, 0]])
def test_impedance_continues_beyond_old_travel_limits(arm, angles):
    for fraction in np.linspace(0, 1, 201):
        command = arm.step(arm.q0 + fraction * np.deg2rad(angles), 0.01)
        assert np.isfinite(command).all()
        assert np.linalg.norm(arm.force) <= 3.0 + 1e-10
    if max(angles) <= 15:
        assert np.linalg.norm(arm.displacement) > 0.06
        assert arm.force @ arm.displacement < 0
    else:
        assert np.linalg.norm(arm.displacement) < 0.06


@pytest.mark.parametrize("axis", range(3))
@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("arm", ["xyz", "joint"], indirect=True)
def test_quantized_push_and_return(arm, axis, direction):
    q = arm.q0.copy()
    sent = q.copy()
    tick = np.pi / 2048

    def quantize(value):
        return arm.q0 + tick * np.rint((value - arm.q0) / tick)

    tail = []
    for i in range(500):
        push = np.eye(3)[axis] * (direction * 0.8 if i < 100 else 0)
        torque = arm.robot.compute_position_jacobian(q).T @ push
        q += 0.4 * (sent - q + (torque - arm.dynamics.gravity(q) + arm.g0) / 16)
        previous = arm.velocity.copy()
        sent = quantize(arm.step(quantize(q), 0.01))
        if arm.joint:
            assert np.linalg.norm(arm.joint.trim) <= 0.2 + 1e-10
        else:
            assert np.linalg.norm(arm.force) <= 3.0 + 1e-10
        assert np.all(np.abs(arm.velocity) <= arm.speed + 1e-10)
        assert np.all(np.abs(arm.velocity - previous) <= arm.acceleration * 0.01 + 1e-10)
        if i >= 400:
            tail.append(arm.displacement.copy())
        if i == 99:
            peak = np.linalg.norm(arm.displacement)
            assert direction * arm.displacement[axis] > 0.004
            if not arm.joint:
                assert direction * arm.force[axis] < 0
    if arm.joint:
        assert np.linalg.norm(arm.displacement) < 0.002
    assert np.linalg.norm(arm.displacement) < 0.8 * peak
    # 编码器量化允许静差，仍需检查最后一秒不再来回摆动。
    assert np.max(np.ptp(tail, axis=0)) < 0.001


@pytest.mark.parametrize("direction", [-1, 1])
def test_holding_still_does_not_ramp_up_stiffness(arm, direction):
    q = arm.q0 + np.deg2rad([0, 0, direction * 2, 0, 0])
    for _ in range(250):
        goal = arm.step(q, 0.01)
    assert abs(goal[2] - arm.q0[2]) > np.deg2rad(1)
    np.testing.assert_allclose(arm.step(q, 0.01), goal, atol=1e-7)


@pytest.mark.parametrize("arm", ["xyz", "joint"], indirect=True)
def test_repeated_vertical_reversals_trip_before_next_command(arm):
    with pytest.raises(RuntimeError, match="上下反复换向"):
        for i in range(200):
            q = arm.q0.copy()
            q[2] += np.deg2rad(1.5 + np.sin(2 * np.pi * i / 50))
            previous = arm.command.copy()
            arm.step(q, 0.01)
    np.testing.assert_array_equal(arm.command, previous)


def test_small_vertical_noise_does_not_trip(arm):
    for i in range(250):
        arm._check_vertical_motion((-1)**i * 0.0005, 0.01)


@pytest.mark.parametrize("arm", ["joint"], indirect=True)
def test_terminal_trim_only_after_retreat(arm):
    axis = np.array([1., 0., 0.])
    j = np.eye(3, 5)
    for distance in (0.006, 0.012, 0.012, 0.012):
        arm.joint.torque(np.zeros(5), np.zeros(5), axis * distance, j)
        assert not arm.joint.trim.any()
    arm.joint.torque(np.zeros(5), np.zeros(5), axis * 0.006, j)
    assert arm.joint.trim[0] < 0
    arm.joint.torque(np.zeros(5), np.zeros(5), axis * 0.0005, j)
    assert not arm.joint.trim.any()
