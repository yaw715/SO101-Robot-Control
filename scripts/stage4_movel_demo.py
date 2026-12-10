
from pathlib import Path
import sys

import numpy as np
import matplotlib.pyplot as plt


# ==================================================
# 1. 配置 Python 搜索路径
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
# 3. 生成测试起始和目标关节配置
# ==================================================

def create_test_configurations(robot):

    q_start = np.deg2rad([
        0,
        -20,
        40,
        -20,
        0,
    ])

    # 目标配置仅用于通过 FK 生成目标 XYZ。
    # MoveL 不会直接插值到这个关节配置。
    q_goal_hint = np.deg2rad([
        5,
        -22,
        43,
        -21,
        3,
    ])

    lower, upper = robot.get_joint_limits()

    for name, q in [
        ("q_start", q_start),
        ("q_goal_hint", q_goal_hint),
    ]:

        if np.any(q < lower) or np.any(q > upper):

            raise ValueError(
                f"{name} exceeds joint limits. "
                "Please choose another test configuration."
            )

    return q_start, q_goal_hint


# ==================================================
# 4. 绘制笛卡尔运动路径
# ==================================================

def plot_cartesian_path(
    robot,
    trajectory
):

    start_position = trajectory.metadata[
        "start_position"
    ]

    target_position = trajectory.metadata[
        "target_position"
    ]

    # 理想笛卡尔直线
    desired_path = np.linspace(
        start_position,
        target_position,
        100
    )

    # 通过 FK 计算实际末端路径
    actual_path = np.array([

        robot.forward_kinematics(q)["position"]

        for q in trajectory.q

    ])

    fig = plt.figure(
        figsize=(10, 8)
    )

    ax = fig.add_subplot(
        111,
        projection="3d"
    )

    ax.plot(
        desired_path[:, 0],
        desired_path[:, 1],
        desired_path[:, 2],
        label="Desired Cartesian Line",
        linestyle="--"
    )

    ax.plot(
        actual_path[:, 0],
        actual_path[:, 1],
        actual_path[:, 2],
        label="Actual Cartesian Path"
    )

    ax.scatter(
        *start_position,
        label="Start",
        marker="o"
    )

    ax.scatter(
        *target_position,
        label="Target",
        marker="x"
    )

    ax.set_xlabel("X (m)")

    ax.set_ylabel("Y (m)")

    ax.set_zlabel("Z (m)")

    ax.set_title("MoveL Cartesian Path")

    ax.legend()

    plt.tight_layout()

    plt.show()


# ==================================================
# 5. 绘制关节轨迹
# ==================================================

def plot_joint_trajectory(trajectory):

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(12, 9),
        sharex=True
    )

    t = trajectory.t

    axes[0].plot(
        t,
        np.rad2deg(trajectory.q)
    )

    axes[0].set_ylabel("Position (deg)")

    axes[0].set_title("MoveL Joint Position")

    axes[0].grid(True)

    axes[1].plot(
        t,
        np.rad2deg(trajectory.qd)
    )

    axes[1].set_ylabel("Velocity (deg/s)")

    axes[1].set_title("Joint Velocity")

    axes[1].grid(True)

    axes[2].plot(
        t,
        np.rad2deg(trajectory.qdd)
    )

    axes[2].set_ylabel("Acceleration (deg/s²)")

    axes[2].set_xlabel("Time (s)")

    axes[2].set_title("Joint Acceleration")

    axes[2].grid(True)

    plt.tight_layout()

    plt.show()


# ==================================================
# 6. 主程序
# ==================================================

def main():

    # ==============================================
    # 1. 加载机器人模型
    # ==============================================

    robot = SO101PinocchioModel(
        URDF_PATH
    )

    planner = SO101MotionPlanner(
        robot
    )

    # ==============================================
    # 2. 生成起始和目标配置
    # ==============================================

    q_start, q_goal_hint = create_test_configurations(
        robot
    )

    # 通过 FK 获得目标末端位置
    target_position = robot.forward_kinematics(
        q_goal_hint
    )["position"]

    print("Start configuration (deg):")

    print(np.rad2deg(q_start))

    print("\nTarget position (m):")

    print(target_position)

    # ==============================================
    # 3. 执行 MoveL
    # ==============================================

    trajectory = planner.movel(

        q_start=q_start,

        target_position=target_position,

        dt=0.01,

        # 末端运动限制
        cartesian_velocity_limit=0.03,

        cartesian_acceleration_limit=0.10,

        cartesian_jerk_limit=1.0,

        # 关节运动限制
        joint_velocity_limits=DEMO_VELOCITY_LIMITS,

        joint_acceleration_limits=DEMO_ACCELERATION_LIMITS,

        joint_jerk_limits=DEMO_JERK_LIMITS,

        ik_tolerance=1e-5,

    )

    # ==============================================
    # 4. 打印结果
    # ==============================================

    print("\n========== MoveL Report ==========")

    print("Duration:")

    print(trajectory.duration)

    print("\nStart joint configuration (deg):")

    print(np.rad2deg(trajectory.q[0]))

    print("\nFinal joint configuration (deg):")

    print(np.rad2deg(trajectory.q[-1]))

    print("\nTarget Cartesian position (m):")

    print(trajectory.metadata["target_position"])

    print("\nMaximum Cartesian error (m):")

    print(trajectory.metadata["max_cartesian_error"])

    print("\nTime scaling factor:")

    print(trajectory.metadata["time_scale"])

    print("\nVelocity ratio:")

    print(trajectory.metadata["velocity_ratio"])

    print("\nAcceleration ratio:")

    print(trajectory.metadata["acceleration_ratio"])

    print("\nJerk ratio:")

    print(trajectory.metadata["jerk_ratio"])

    print("\nMaximum IK iterations:")

    print(trajectory.metadata["max_ik_iterations"])

    print("\n==================================")

    # ==============================================
    # 5. 绘制笛卡尔路径
    # ==============================================

    plot_cartesian_path(
        robot,
        trajectory
    )

    # ==============================================
    # 6. 绘制关节轨迹
    # ==============================================

    plot_joint_trajectory(
        trajectory
    )


if __name__ == "__main__":
    main()
