from types import SimpleNamespace

import numpy as np
import pytest

from config.robot_config import CAMERA_URDF_PATH
from so101.control.arm_admittance import ArmAdmittance, JointVelocityObserver
from so101.dynamics import SO101Dynamics
from so101.model.pinocchio_model import SO101PinocchioModel


@pytest.fixture
def control():
    dynamics = SO101Dynamics(SO101PinocchioModel(CAMERA_URDF_PATH))
    limits = SimpleNamespace(velocity=np.full(5, 0.4), acceleration=np.full(5, 0.8))
    q = np.deg2rad([0, -20, 40, -20, 0])
    return ArmAdmittance(dynamics, q, q + dynamics.gravity(q)/16, limits, [16]*5)


def test_static_tare_no_drift(control):
    for _ in range(100):
        goal, force = control.step(control.q0, control.sent0, 0.023)
    np.testing.assert_array_equal(goal, control.sent0)
    np.testing.assert_array_equal(force, np.zeros(3))


@pytest.mark.parametrize("direction", [-1, 1])
def test_quantized_velocity_estimate(direction):
    observer = JointVelocityObserver(np.zeros(5))
    elapsed = 0.0
    for i in range(150):
        dt = (0.01, 0.015, 0.02)[i % 3]
        elapsed += dt
        angle = round(direction * 2.2 * elapsed * 4096 / 360) * 360 / 4096
        q = np.full(5, np.deg2rad(angle))
        speed = np.full(5, np.deg2rad(direction * 4.38 * (i % 2)))
        v = observer.update(q, dt, speed)
        if i >= 50:
            np.testing.assert_allclose(np.rad2deg(v), direction * 2.2, atol=0.65)
    for _ in range(100):
        v = observer.update(q, 0.01, np.zeros(5))
    assert np.max(np.abs(v)) < 1e-8


def test_assist_bounded_and_cannot_self_start(control):
    for i in range(60):
        speed = np.full(5, np.deg2rad(4.38 * (i % 2)))
        goal, _ = control.step(control.q0, control.sent0, 0.01, speed)
        np.testing.assert_array_equal(goal, control.sent0)
    q = control.q0.copy()
    for _ in range(10):
        q[0] += np.deg2rad(0.05)
        control.step(q, control.sent0, 0.01, speed)
    assert 0 < control.velocity_assist[0] <= 0.35 * control.observer.velocity[0]
    control.step(control.q0, control.sent0, 0.01)
    assert not control.velocity_assist.any()


def test_passive_base_cannot_drive_other_axes(control):
    limits = SimpleNamespace(velocity=control.speed_limit, acceleration=control.acceleration)
    arm = ArmAdmittance(control.dynamics, control.q0, control.sent0, limits,
                        [16]*5, j1_damping=True)
    q = control.q0.copy()
    for _ in range(60):
        q[0] += np.deg2rad(0.3)
        goal, _ = arm.step(q, control.sent0, 0.01)
        assert goal[0] == q[0] and arm.velocity[0] == arm.deflection[0] == 0
        np.testing.assert_allclose(goal[1:], control.sent0[1:], atol=1e-7)


@pytest.mark.parametrize("direction", [1, -1])
def test_push_and_release(control, direction):
    # 位置伺服的准静态弹性与跟随延迟，施力 1 s 后撤力。
    q, sent = control.q0.copy(), control.sent0.copy()
    for i in range(240):
        push = np.array([0, direction * 1.6 if i < 50 else 0, 0])
        torque = control.robot.compute_position_jacobian(q).T @ push
        q += 0.4 * (sent - q + (torque - control.dynamics.gravity(q)) / 16)
        goal, _ = control.step(q, sent, 0.02)
        assert np.all(np.abs(goal - sent) <= control.speed_limit * 0.02 + 1e-10)
        sent = goal
        if i == 140:
            settled = q.copy()
    assert direction * (control.position(q) - control.admittance.x0)[1] > 0.004
    np.testing.assert_allclose(q, settled, atol=0.0005)
    assert np.linalg.norm(control.admittance.xd) < 1e-5


def test_limit_diagnostics(control):
    control.admittance.max_velocity = 0.005
    push = np.deg2rad([2, 0, 0, 0, 0])
    control.step(control.q0 + push, control.sent0, 0.01)
    assert control.joint_limited and control.accel_limited
    assert control.cartesian_limited
    for _ in range(30):
        control.step(control.reference + push, control.command, 0.01)
    assert control.cartesian_limited
    assert control.reference_speed == pytest.approx(0.005)
    assert not control.accel_limited
    control.reset(control.q0, control.sent0)
    control.step(control.q0, control.sent0, 0.01)
    assert not (control.cartesian_limited or control.joint_limited or control.accel_limited)
    assert control.reference_speed == 0


@pytest.mark.parametrize("axis", range(3))
@pytest.mark.parametrize("push", [0.0, -1.0])
def test_natural_damping_on_release_and_reversal(control, axis, push, monkeypatch):
    from copy import deepcopy

    model = control.admittance
    model.xd[axis] = 0.04
    model.force_filtered[axis] = 0.3
    force = np.eye(3)[axis] * push
    expected = deepcopy(model)
    expected.step(force)
    monkeypatch.setattr(control, "estimate_force", lambda q, sent: force)
    control.step(control.q0, control.sent0, model.dt)
    np.testing.assert_allclose(model.xd, expected.xd)
    np.testing.assert_allclose(model.force_filtered, expected.force_filtered)


@pytest.mark.parametrize("direction", [-1, 1])
def test_j1_assist_respects_one_tick_and_global_disable(control, direction):
    limits = SimpleNamespace(velocity=control.speed_limit, acceleration=control.acceleration)
    tick = direction * np.pi / 2048

    def response(follow, j1_follow):
        arm = ArmAdmittance(control.dynamics, control.q0, control.sent0, limits, [16]*5,
                            follow=follow, j1_follow=j1_follow, deadband=2)
        q = control.q0.copy()
        q[0] += tick
        goal, _ = arm.step(q, control.sent0, 0.02)
        np.testing.assert_array_equal(goal, control.sent0)
        # 第一帧受加速度上限约束，持续两个计数的偏转后再比较跟随量。
        for _ in range(5):
            q[0] = goal[0] + 2 * tick
            goal, _ = arm.step(q, goal, 0.02)
        np.testing.assert_allclose(goal[1:], control.sent0[1:], atol=1e-9, rtol=0)
        return direction * (goal[0] - control.sent0[0])

    assert response(18, 45) > response(18, 30) > response(18, 18) > 0
    assert response(0, 30) == response(18, 0) == 0


@pytest.mark.parametrize("axis", [0, 2])
def test_release_with_stiffness_mismatch(control, axis):
    dynamics = control.dynamics
    limits = SimpleNamespace(velocity=np.deg2rad([40]*5), acceleration=np.deg2rad([120]*5))
    q0 = np.deg2rad([0, -54, 25, 68, -90])
    arm = ArmAdmittance(dynamics, q0, q0, limits, [16]*5)
    q, sent = q0.copy(), q0.copy()
    tick = 2 * np.pi / 4096
    for i in range(320):
        push = np.eye(3)[axis] * (1.2 if i < 50 else 0)
        torque = arm.robot.compute_position_jacobian(q).T @ push
        # 实际刚度 10，估计刚度 16。量化反馈和指令以复现逐计数下滑。
        q += 0.4 * (sent - q + (torque - dynamics.gravity(q) + arm.g0) / 10)
        measured = q0 + tick * np.rint((q - q0) / tick)
        command, _ = arm.step(measured, sent, 0.02)
        sent = q0 + tick * np.rint((command - q0) / tick)
        if i == 120:
            settled = sent.copy()
        if i > 120:
            np.testing.assert_array_equal(sent, settled)
    assert arm.pitch_hold and not arm.pitch_settling
    assert np.linalg.norm(arm.velocity) < 1e-5
    arm.step(measured + np.deg2rad([0, 1.5, 0, 0, 0]), sent, 0.02)
    assert not arm.pitch_hold


def test_timing_guard(control):
    with pytest.raises(RuntimeError, match="周期"):
        control.step(control.q0, control.command, 0.12)


@pytest.mark.parametrize("direction", [-1, 1])
def test_continuous_drag_and_reverse(control, direction):
    model = control.admittance
    push = np.deg2rad([direction * 2, 0, 0, 0, 0])
    for _ in range(220):
        previous = control.reference.copy()
        control.step(previous + push, control.command, 0.02)
        jacobian = control.robot.compute_position_jacobian(previous)
        assert np.linalg.norm(jacobian @ control.velocity) <= model.max_velocity + 1e-10
    distance = np.linalg.norm(model.x - model.x0)
    assert distance > 0.1
    for _ in range(100):
        control.step(control.reference - push, control.command, 0.02)
    assert np.linalg.norm(model.x - model.x0) < distance - 0.02


def test_wrist_can_rotate_past_fifteen_degrees(control):
    for _ in range(100):
        measured = control.reference + np.deg2rad([0, 0, 0, 0, 1.2])
        control.step(measured, control.command, 0.02)
    assert control.reference[4] - control.q0[4] > np.deg2rad(15)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_light_push_changes_encoder_targets(control, axis):
    # 实测姿态附近的准静态位置环，反馈与指令均量化到编码器分辨率。
    tick = 2 * np.pi / 4096
    q0 = np.deg2rad([0, -54, 25, 68, -90])
    control.reset(q0, q0)
    q, sent = q0.copy(), q0.copy()
    for i in range(170):
        push = np.eye(3)[axis] * (0.5 if i < 50 else 0)
        torque = control.robot.compute_position_jacobian(q).T @ push
        dg = control.dynamics.gravity(q) - control.g0
        q += 0.4 * (sent - q + (torque - dg) / 16)
        measured = q0 + tick * np.rint((q - q0) / tick)
        goal, _ = control.step(measured, sent, 0.02)
        sent = q0 + tick * np.rint((goal - q0) / tick)
        if i == 115:
            settled = sent.copy()
    assert (control.position(sent) - control.admittance.x0)[axis] > 0.002
    np.testing.assert_allclose(sent, settled, atol=tick)


def test_rotation_follows_even_when_xyz_force_is_small(control):
    q = control.q0 + np.deg2rad([0, 0, 0, 0, 0.5])
    sent = control.sent0.copy()
    for _ in range(10):
        sent, force = control.step(q, sent, 0.02)
        np.testing.assert_allclose(force, 0)
    assert sent[4] - control.sent0[4] > np.deg2rad(0.18)
