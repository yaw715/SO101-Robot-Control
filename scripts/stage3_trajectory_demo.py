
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
# 2. 导入机器人配置
# ==================================================

from config.robot_config import (
    URDF_PATH,
    ARM_JOINT_NAMES,
)

from config.motion_limits import (
    DEMO_VELOCITY_LIMITS,
    DEMO_ACCELERATION_LIMITS,
    DEMO_JERK_LIMITS,
    DEMO_Q_START,
    DEMO_Q_GOAL,
    DEMO_DT,
    POLYNOMIAL_DURATION,
)

from so101.model.pinocchio_model import (
    SO101PinocchioModel,
)

from so101.planning import (
    cubic_polynomial_trajectory,
    quintic_polynomial_trajectory,
    trapezoidal_trajectory,
    s_curve_trajectory,
)


# ==================================================
# 3. 检查关节位置限制
# ==================================================

def check_joint_position_limits(robot, q_start, q_goal):

    lower, upper = robot.get_joint_limits()

    if np.any(q_start < lower) or np.any(q_start > upper):
        raise ValueError(
            "Starting configuration exceeds joint limits"
        )

    if np.any(q_goal < lower) or np.any(q_goal > upper):
        raise ValueError(
            "Goal configuration exceeds joint limits"
        )

    print("Joint position limits: PASS")


# ==================================================
# 4. 打印轨迹统计信息
# ==================================================

def print_trajectory_report(name, trajectory):

    max_velocity = np.max(
        np.abs(trajectory.qd),
        axis=0
    )

    max_acceleration = np.max(
        np.abs(trajectory.qdd),
        axis=0
    )

    print("\n====================================")

    print("Trajectory:", name)

    print("Duration:", trajectory.duration)

    print("Number of samples:", len(trajectory.t))

    print("\nMaximum velocity (deg/s):")

    print(np.round(
        np.rad2deg(max_velocity),
        3
    ))

    print("\nMaximum acceleration (deg/s^2):")

    print(np.round(
        np.rad2deg(max_acceleration),
        3
    ))

    velocity_ok = np.all(
        max_velocity <= DEMO_VELOCITY_LIMITS + 1e-8
    )

    acceleration_ok = np.all(
        max_acceleration <= DEMO_ACCELERATION_LIMITS + 1e-8
    )

    print("\nVelocity limit:", velocity_ok)

    print("Acceleration limit:", acceleration_ok)

    if trajectory.qddd is not None:

        max_jerk = np.max(
            np.abs(trajectory.qddd),
            axis=0
        )

        jerk_ok = np.all(
            max_jerk <= DEMO_JERK_LIMITS + 1e-8
        )

        print("\nMaximum jerk (deg/s^3):")

        print(np.round(
            np.rad2deg(max_jerk),
            3
        ))

        print("Jerk limit:", jerk_ok)

    else:

        print("\nJerk: undefined at ideal trapezoid switching points")

    print("====================================")


# ==================================================
# 5. 绘制单种轨迹
# ==================================================

def plot_trajectory(name, trajectory):

    t = trajectory.t

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(12, 11),
        sharex=True
    )

    fig.suptitle(
        f"{name} Trajectory",
        fontsize=15
    )

    # ==============================================
    # 位置
    # ==============================================

    for i, joint_name in enumerate(ARM_JOINT_NAMES):

        axes[0].plot(
            t,
            np.rad2deg(trajectory.q[:, i]),
            label=joint_name
        )

    axes[0].set_ylabel("Position (deg)")

    axes[0].set_title("Joint Position")

    axes[0].grid(True)

    axes[0].legend(ncol=3)

    # ==============================================
    # 速度
    # ==============================================

    for i, joint_name in enumerate(ARM_JOINT_NAMES):

        axes[1].plot(
            t,
            np.rad2deg(trajectory.qd[:, i]),
            label=joint_name
        )

    axes[1].set_ylabel("Velocity (deg/s)")

    axes[1].set_title("Joint Velocity")

    axes[1].grid(True)

    # ==============================================
    # 加速度
    # ==============================================

    for i, joint_name in enumerate(ARM_JOINT_NAMES):

        axes[2].plot(
            t,
            np.rad2deg(trajectory.qdd[:, i]),
            label=joint_name
        )

    axes[2].set_ylabel("Acceleration (deg/s^2)")

    axes[2].set_title("Joint Acceleration")

    axes[2].grid(True)

    # ==============================================
    # 加加速度
    # ==============================================

    if trajectory.qddd is not None:

        for i, joint_name in enumerate(ARM_JOINT_NAMES):

            axes[3].plot(
                t,
                np.rad2deg(trajectory.qddd[:, i]),
                label=joint_name
            )

        axes[3].set_ylabel("Jerk (deg/s^3)")

    else:

        axes[3].text(
            0.5,
            0.5,
            "Ideal trapezoid: jerk is undefined at switching points",
            ha="center",
            va="center",
            transform=axes[3].transAxes
        )

    axes[3].set_title("Joint Jerk")

    axes[3].set_xlabel("Time (s)")

    axes[3].grid(True)

    fig.tight_layout()

    plt.show()


# ==================================================
# 6. 四种算法位置对比
# ==================================================

def plot_position_comparison(trajectories):

    plt.figure(figsize=(11, 6))

    for name, trajectory in trajectories.items():

        plt.plot(
            trajectory.t,
            np.rad2deg(trajectory.q[:, 0]),
            label=name
        )

    plt.xlabel("Time (s)")

    plt.ylabel("Shoulder Pan Position (deg)")

    plt.title("Trajectory Position Comparison")

    plt.grid(True)

    plt.legend()

    plt.tight_layout()

    plt.show()


# ==================================================
# 7. 主程序
# ==================================================

def main():

    # ==============================================
    # 1. 加载 Pinocchio 模型
    # ==============================================

    robot = SO101PinocchioModel(
        URDF_PATH
    )

    # 检查起点和终点关节限位
    check_joint_position_limits(
        robot,
        DEMO_Q_START,
        DEMO_Q_GOAL
    )

    # ==============================================
    # 2. 三次多项式
    # ==============================================

    cubic = cubic_polynomial_trajectory(
        q_start=DEMO_Q_START,
        q_goal=DEMO_Q_GOAL,
        duration=POLYNOMIAL_DURATION,
        dt=DEMO_DT,
    )

    # ==============================================
    # 3. 五次多项式
    # ==============================================

    quintic = quintic_polynomial_trajectory(
        q_start=DEMO_Q_START,
        q_goal=DEMO_Q_GOAL,
        duration=POLYNOMIAL_DURATION,
        dt=DEMO_DT,
    )

    # ==============================================
    # 4. 梯形速度规划
    # ==============================================

    trapezoidal = trapezoidal_trajectory(
        q_start=DEMO_Q_START,
        q_goal=DEMO_Q_GOAL,
        velocity_limits=DEMO_VELOCITY_LIMITS,
        acceleration_limits=DEMO_ACCELERATION_LIMITS,
        dt=DEMO_DT,
    )

    # ==============================================
    # 5. S 曲线规划
    # ==============================================

    s_curve = s_curve_trajectory(
        q_start=DEMO_Q_START,
        q_goal=DEMO_Q_GOAL,
        velocity_limits=DEMO_VELOCITY_LIMITS,
        acceleration_limits=DEMO_ACCELERATION_LIMITS,
        jerk_limits=DEMO_JERK_LIMITS,
        dt=DEMO_DT,
    )

    # ==============================================
    # 6. 整理结果
    # ==============================================

    trajectories = {
        "Cubic Polynomial": cubic,
        "Quintic Polynomial": quintic,
        "Trapezoidal": trapezoidal,
        "S-Curve": s_curve,
    }

    # ==============================================
    # 7. 打印各算法数据
    # ==============================================

    for name, trajectory in trajectories.items():

        print_trajectory_report(
            name,
            trajectory
        )

    # ==============================================
    # 8. 绘制四种算法的轨迹
    # ==============================================

    for name, trajectory in trajectories.items():

        plot_trajectory(
            name,
            trajectory
        )

    # ==============================================
    # 9. 位置对比
    # ==============================================

    plot_position_comparison(
        trajectories
    )


if __name__ == "__main__":
    main()