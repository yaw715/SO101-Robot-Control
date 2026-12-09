
from pathlib import Path
import sys

import numpy as np
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT / "src"))


from so101.planning import (
    cubic_polynomial_trajectory,
    quintic_polynomial_trajectory,
    trapezoidal_trajectory,
    s_curve_trajectory,
)


# ==================================================
# 测试公共参数
# ==================================================

@pytest.fixture
def joint_data():

    q_start = np.zeros(5)

    q_goal = np.deg2rad([
        20,
        -15,
        25,
        -20,
        15,
    ])

    return q_start, q_goal


@pytest.fixture
def motion_limits():

    velocity_limits = np.deg2rad([
        45, 45, 60, 60, 60
    ])

    acceleration_limits = np.deg2rad([
        90, 90, 120, 120, 120
    ])

    jerk_limits = np.deg2rad([
        600, 600, 720, 720, 720
    ])

    return (
        velocity_limits,
        acceleration_limits,
        jerk_limits
    )


# ==================================================
# 1. 三次多项式测试
# ==================================================

def test_cubic_boundary_conditions(joint_data):

    q_start, q_goal = joint_data

    trajectory = cubic_polynomial_trajectory(
        q_start,
        q_goal,
        duration=2.0,
        dt=0.01
    )

    # 起点位置
    assert np.allclose(
        trajectory.q[0],
        q_start
    )

    # 终点位置
    assert np.allclose(
        trajectory.q[-1],
        q_goal
    )

    # 起点速度
    assert np.allclose(
        trajectory.qd[0],
        0.0
    )

    # 终点速度
    assert np.allclose(
        trajectory.qd[-1],
        0.0
    )

    assert trajectory.q.shape[1] == 5


# ==================================================
# 2. 五次多项式测试
# ==================================================

def test_quintic_boundary_conditions(joint_data):

    q_start, q_goal = joint_data

    trajectory = quintic_polynomial_trajectory(
        q_start,
        q_goal,
        duration=2.0,
        dt=0.01
    )

    assert np.allclose(
        trajectory.q[0],
        q_start
    )

    assert np.allclose(
        trajectory.q[-1],
        q_goal
    )

    assert np.allclose(
        trajectory.qd[0],
        0.0
    )

    assert np.allclose(
        trajectory.qd[-1],
        0.0
    )

    assert np.allclose(
        trajectory.qdd[0],
        0.0
    )

    assert np.allclose(
        trajectory.qdd[-1],
        0.0
    )


# ==================================================
# 3. 梯形速度测试
# ==================================================

def test_trapezoidal_trajectory(
    joint_data,
    motion_limits
):

    q_start, q_goal = joint_data

    velocity_limits, acceleration_limits, _ = motion_limits

    trajectory = trapezoidal_trajectory(
        q_start,
        q_goal,
        velocity_limits,
        acceleration_limits,
        dt=0.01
    )

    # 起点和终点
    assert np.allclose(
        trajectory.q[0],
        q_start
    )

    assert np.allclose(
        trajectory.q[-1],
        q_goal
    )

    # 起点和终点速度
    assert np.allclose(
        trajectory.qd[0],
        0.0
    )

    assert np.allclose(
        trajectory.qd[-1],
        0.0
    )

    # 速度限制
    max_velocity = np.max(
        np.abs(trajectory.qd),
        axis=0
    )

    assert np.all(
        max_velocity <= velocity_limits + 1e-8
    )

    # 加速度限制
    max_acceleration = np.max(
        np.abs(trajectory.qdd),
        axis=0
    )

    assert np.all(
        max_acceleration <= acceleration_limits + 1e-8
    )

    # 理想梯形速度的 jerk 不定义为普通有限数组
    assert trajectory.qddd is None


# ==================================================
# 4. S 曲线测试
# ==================================================

def test_s_curve_trajectory(
    joint_data,
    motion_limits
):

    q_start, q_goal = joint_data

    (
        velocity_limits,
        acceleration_limits,
        jerk_limits
    ) = motion_limits

    trajectory = s_curve_trajectory(
        q_start,
        q_goal,
        velocity_limits,
        acceleration_limits,
        jerk_limits,
        dt=0.01
    )

    # 起点和终点位置
    assert np.allclose(
        trajectory.q[0],
        q_start
    )

    assert np.allclose(
        trajectory.q[-1],
        q_goal
    )

    # 起点和终点速度
    assert np.allclose(
        trajectory.qd[0],
        0.0
    )

    assert np.allclose(
        trajectory.qd[-1],
        0.0
    )

    # 起点和终点加速度
    assert np.allclose(
        trajectory.qdd[0],
        0.0
    )

    assert np.allclose(
        trajectory.qdd[-1],
        0.0
    )

    # 速度限制
    max_velocity = np.max(
        np.abs(trajectory.qd),
        axis=0
    )

    assert np.all(
        max_velocity <= velocity_limits + 1e-8
    )

    # 加速度限制
    max_acceleration = np.max(
        np.abs(trajectory.qdd),
        axis=0
    )

    assert np.all(
        max_acceleration <= acceleration_limits + 1e-8
    )

    # 加加速度限制
    max_jerk = np.max(
        np.abs(trajectory.qddd),
        axis=0
    )

    assert np.all(
        max_jerk <= jerk_limits + 1e-8
    )


# ==================================================
# 5. 时间采样测试
# ==================================================

def test_time_samples(joint_data):

    q_start, q_goal = joint_data

    trajectory = cubic_polynomial_trajectory(
        q_start,
        q_goal,
        duration=1.03,
        dt=0.01
    )

    assert trajectory.t[0] == 0.0

    assert np.isclose(
        trajectory.t[-1],
        1.03
    )

    assert np.all(
        np.diff(trajectory.t) > 0
    )

    assert np.all(
        np.diff(trajectory.t) <= 0.01 + 1e-12
    )


# ==================================================
# 6. 非法输入测试
# ==================================================

def test_invalid_duration(joint_data):

    q_start, q_goal = joint_data

    with pytest.raises(ValueError):

        cubic_polynomial_trajectory(
            q_start,
            q_goal,
            duration=-1.0,
            dt=0.01
        )


def test_invalid_joint_limits(joint_data):

    q_start, q_goal = joint_data

    with pytest.raises(ValueError):

        trapezoidal_trajectory(
            q_start,
            q_goal,
            velocity_limits=-1.0,
            acceleration_limits=1.0,
            dt=0.01
        )


def test_zero_displacement_raises():

    q = np.zeros(5)

    with pytest.raises(ValueError):

        s_curve_trajectory(
            q,
            q,
            velocity_limits=1.0,
            acceleration_limits=2.0,
            jerk_limits=10.0,
            dt=0.01
        )
