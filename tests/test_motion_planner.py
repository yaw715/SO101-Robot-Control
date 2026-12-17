
from pathlib import Path
import sys

import numpy as np
import pytest


# ==================================================
# 1. 项目路径
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT))

sys.path.insert(0, str(PROJECT_ROOT / "src"))


# ==================================================
# 2. 导入模块
# ==================================================

from config.robot_config import URDF_PATH

from config.motion_limits import (
    DEMO_VELOCITY_LIMITS,
    DEMO_ACCELERATION_LIMITS,
    DEMO_JERK_LIMITS,
)

from so101.model.pinocchio_model import (
    SO101PinocchioModel
)

from so101.motion import (
    SO101MotionPlanner
)


# ==================================================
# 3. Fixture
# ==================================================

@pytest.fixture(scope="module")
def robot():

    return SO101PinocchioModel(
        URDF_PATH
    )


@pytest.fixture(scope="module")
def planner(robot):

    return SO101MotionPlanner(
        robot
    )


# ==================================================
# 4. MoveJ 测试
# ==================================================

def test_movej_s_curve(planner):

    q_start = np.deg2rad([
        0, 0, 0, 0, 0
    ])

    q_goal = np.deg2rad([
        20, -15, 25, -20, 15
    ])

    trajectory = planner.movej(

        q_start=q_start,

        q_goal=q_goal,

        method="s_curve",

        dt=0.01,

        velocity_limits=DEMO_VELOCITY_LIMITS,

        acceleration_limits=DEMO_ACCELERATION_LIMITS,

        jerk_limits=DEMO_JERK_LIMITS,

    )

    # 起始位置
    assert np.allclose(
        trajectory.q[0],
        q_start
    )

    # 目标位置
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
        max_velocity <= DEMO_VELOCITY_LIMITS + 1e-8
    )


def test_movej_cubic(planner):

    q_start = np.zeros(5)

    q_goal = np.deg2rad([
        20, -15, 25, -20, 15
    ])

    trajectory = planner.movej(

        q_start=q_start,

        q_goal=q_goal,

        method="cubic",

        duration=2.5,

        dt=0.01,

        velocity_limits=DEMO_VELOCITY_LIMITS,

        acceleration_limits=DEMO_ACCELERATION_LIMITS,

        jerk_limits=DEMO_JERK_LIMITS,

    )

    assert trajectory.metadata["command"] == "MoveJ"

    assert np.allclose(
        trajectory.q[-1],
        q_goal
    )


def test_movej_quintic(planner):

    q_start = np.zeros(5)

    q_goal = np.deg2rad([
        20, -15, 25, -20, 15
    ])

    trajectory = planner.movej(

        q_start=q_start,

        q_goal=q_goal,

        method="quintic",

        duration=2.5,

        dt=0.01,

        velocity_limits=DEMO_VELOCITY_LIMITS,

        acceleration_limits=DEMO_ACCELERATION_LIMITS,

        jerk_limits=DEMO_JERK_LIMITS,

    )

    assert np.allclose(
        trajectory.q[0],
        q_start
    )

    assert np.allclose(
        trajectory.q[-1],
        q_goal
    )


def test_movej_trapezoidal(planner):

    q_start = np.zeros(5)

    q_goal = np.deg2rad([
        20, -15, 25, -20, 15
    ])

    trajectory = planner.movej(

        q_start=q_start,

        q_goal=q_goal,

        method="trapezoidal",

        dt=0.01,

        velocity_limits=DEMO_VELOCITY_LIMITS,

        acceleration_limits=DEMO_ACCELERATION_LIMITS,

    )

    assert np.allclose(
        trajectory.q[0],
        q_start
    )

    assert np.allclose(
        trajectory.q[-1],
        q_goal
    )


# ==================================================
# 5. MoveL 测试
# ==================================================

def test_movel_near_elbow_limit(robot, planner):
    # 无权重的逆解会反复向 J3 上限外更新，在直线前段停止收敛。
    start = np.deg2rad([4, -97, 92, 43, -90])
    target = robot.forward_kinematics(np.deg2rad([0, -6, 21, 56, -99]))["position"]
    trajectory = planner.movel(
        start, target, dt=0.02,
        joint_velocity_limits=DEMO_VELOCITY_LIMITS,
        joint_acceleration_limits=DEMO_ACCELERATION_LIMITS,
        joint_jerk_limits=DEMO_JERK_LIMITS,
    )
    assert np.all(trajectory.q >= planner.lower_limits)
    assert np.all(trajectory.q <= planner.upper_limits)
    assert trajectory.metadata["max_cartesian_error"] < 1e-4


def test_movel_cartesian_line(
    robot,
    planner
):

    q_start = np.deg2rad([
        0,
        -20,
        40,
        -20,
        0,
    ])

    q_goal_hint = np.deg2rad([
        5,
        -22,
        43,
        -21,
        3,
    ])

    # 通过 FK 生成目标 XYZ
    target_position = robot.forward_kinematics(
        q_goal_hint
    )["position"]

    trajectory = planner.movel(

        q_start=q_start,

        target_position=target_position,

        dt=0.01,

        cartesian_velocity_limit=0.03,

        cartesian_acceleration_limit=0.10,

        cartesian_jerk_limit=1.0,

        joint_velocity_limits=DEMO_VELOCITY_LIMITS,

        joint_acceleration_limits=DEMO_ACCELERATION_LIMITS,

        joint_jerk_limits=DEMO_JERK_LIMITS,

        ik_tolerance=1e-5,

    )

    # 检查起点
    assert np.allclose(
        trajectory.q[0],
        q_start
    )

    # 检查末端最终位置
    final_position = robot.forward_kinematics(
        trajectory.q[-1]
    )["position"]

    assert np.linalg.norm(
        final_position - target_position
    ) < 1e-4

    # 检查末端直线路径误差
    assert (
        trajectory.metadata["max_cartesian_error"]
        < 1e-4
    )

    # 检查关节运动限制
    max_velocity = np.max(
        np.abs(trajectory.qd),
        axis=0
    )

    max_acceleration = np.max(
        np.abs(trajectory.qdd),
        axis=0
    )

    max_jerk = np.max(
        np.abs(trajectory.qddd),
        axis=0
    )

    assert np.all(
        max_velocity <= DEMO_VELOCITY_LIMITS + 1e-6
    )

    assert np.all(
        max_acceleration <= DEMO_ACCELERATION_LIMITS + 1e-6
    )

    assert np.all(
        max_jerk <= DEMO_JERK_LIMITS + 1e-6
    )


# ==================================================
# 6. 非法输入测试
# ==================================================

def test_movej_identical_configuration(planner):

    q = np.zeros(5)

    with pytest.raises(ValueError):

        planner.movej(

            q_start=q,

            q_goal=q,

            method="s_curve",

            velocity_limits=DEMO_VELOCITY_LIMITS,

            acceleration_limits=DEMO_ACCELERATION_LIMITS,

            jerk_limits=DEMO_JERK_LIMITS,

        )


def test_movel_invalid_target(planner):

    q_start = np.zeros(5)

    with pytest.raises(ValueError):

        planner.movel(

            q_start=q_start,

            target_position=np.array([0.1, 0.2]),

            joint_velocity_limits=DEMO_VELOCITY_LIMITS,

            joint_acceleration_limits=DEMO_ACCELERATION_LIMITS,

            joint_jerk_limits=DEMO_JERK_LIMITS,

        )


import numpy as np
import pytest

from config.robot_config import URDF_PATH

from so101.model.pinocchio_model import (
    SO101PinocchioModel
)


@pytest.fixture(scope="module")
def robot():

    return SO101PinocchioModel(
        URDF_PATH
    )


def test_pose_ik_reachable(robot):

    q_goal = np.deg2rad([
        5,
        -22,
        43,
        -21,
        3,
    ])

    target_pose = robot.forward_kinematics(
        q_goal
    )

    result = robot.inverse_kinematics_pose(

        target_position=target_pose["position"],

        target_rotation=target_pose["rotation"],

        q_init=q_goal,

    )

    assert result["success"]

    assert result["position_error"] < 1e-4

    assert result["orientation_error"] < 1e-3


def test_pose_ik_unreachable(robot):

    q_init = np.deg2rad([
        0,
        -20,
        40,
        -20,
        0,
    ])

    result = robot.inverse_kinematics_pose(

        target_position=np.array([
            5.0,
            5.0,
            5.0,
        ]),

        target_rotation=np.eye(3),

        q_init=q_init,

        max_iterations=100,

    )

    # 不可达目标不应被误判为成功
    assert not result["success"]


def test_pose_ik_invalid_rotation(robot):

    q_init = np.zeros(5)

    invalid_rotation = np.ones((3, 3))

    with pytest.raises(ValueError):

        robot.inverse_kinematics_pose(

            target_position=np.zeros(3),

            target_rotation=invalid_rotation,

            q_init=q_init,

        )

