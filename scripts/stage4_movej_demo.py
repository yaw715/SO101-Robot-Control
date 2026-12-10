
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
# 2. 导入项目模块
# ==================================================

from config.robot_config import URDF_PATH

from config.motion_limits import (
    DEMO_Q_START,
    DEMO_Q_GOAL,
    DEMO_VELOCITY_LIMITS,
    DEMO_ACCELERATION_LIMITS,
    DEMO_JERK_LIMITS,
    DEMO_DT,
)

from so101.model.pinocchio_model import (
    SO101PinocchioModel
)

from so101.motion import (
    SO101MotionPlanner
)


# ==================================================
# 3. 绘制轨迹
# ==================================================

def plot_trajectory(trajectory):

    t = trajectory.t

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(12, 11),
        sharex=True
    )

    fig.suptitle(
        f"MoveJ - {trajectory.method}",
        fontsize=15
    )

    # ==============================================
    # 位置
    # ==============================================

    axes[0].plot(
        t,
        np.rad2deg(trajectory.q)
    )

    axes[0].set_ylabel("Position (deg)")

    axes[0].set_title("Joint Position")

    axes[0].grid(True)

    # ==============================================
    # 速度
    # ==============================================

    axes[1].plot(
        t,
        np.rad2deg(trajectory.qd)
    )

    axes[1].set_ylabel("Velocity (deg/s)")

    axes[1].set_title("Joint Velocity")

    axes[1].grid(True)

    # ==============================================
    # 加速度
    # ==============================================

    axes[2].plot(
        t,
        np.rad2deg(trajectory.qdd)
    )

    axes[2].set_ylabel("Acceleration (deg/s²)")

    axes[2].set_title("Joint Acceleration")

    axes[2].grid(True)

    # ==============================================
    # 加加速度
    # ==============================================

    if trajectory.qddd is not None:

        axes[3].plot(
            t,
            np.rad2deg(trajectory.qddd)
        )

        axes[3].set_ylabel("Jerk (deg/s³)")

    axes[3].set_title("Joint Jerk")

    axes[3].set_xlabel("Time (s)")

    axes[3].grid(True)

    fig.tight_layout()

    plt.show()


# ==================================================
# 4. 打印轨迹报告
# ==================================================

def print_report(trajectory):

    print("\n====================================")

    print("MoveJ planning method:")

    print(trajectory.method)

    print("\nDuration:")

    print(trajectory.duration)

    print("\nStart configuration (deg):")

    print(np.rad2deg(trajectory.q[0]))

    print("\nGoal configuration (deg):")

    print(np.rad2deg(trajectory.q[-1]))

    print("\nMaximum joint velocity (deg/s):")

    print(np.rad2deg(
        np.max(np.abs(trajectory.qd), axis=0)
    ))

    print("\nMaximum joint acceleration (deg/s²):")

    print(np.rad2deg(
        np.max(np.abs(trajectory.qdd), axis=0)
    ))

    if trajectory.qddd is not None:

        print("\nMaximum joint jerk (deg/s³):")

        print(np.rad2deg(
            np.max(np.abs(trajectory.qddd), axis=0)
        ))

    print("====================================")


# ==================================================
# 5. 主程序
# ==================================================

def main():

    # 加载机器人模型
    robot = SO101PinocchioModel(
        URDF_PATH
    )

    # 创建运动规划器
    planner = SO101MotionPlanner(
        robot
    )

    # ==============================================
    # 1. 三次多项式
    # ==============================================

    cubic = planner.movej(
        q_start=DEMO_Q_START,
        q_goal=DEMO_Q_GOAL,
        method="cubic",
        duration=2.5,
        dt=DEMO_DT,
        velocity_limits=DEMO_VELOCITY_LIMITS,
        acceleration_limits=DEMO_ACCELERATION_LIMITS,
        jerk_limits=DEMO_JERK_LIMITS,
    )

    # ==============================================
    # 2. 五次多项式
    # ==============================================

    quintic = planner.movej(
        q_start=DEMO_Q_START,
        q_goal=DEMO_Q_GOAL,
        method="quintic",
        duration=2.5,
        dt=DEMO_DT,
        velocity_limits=DEMO_VELOCITY_LIMITS,
        acceleration_limits=DEMO_ACCELERATION_LIMITS,
        jerk_limits=DEMO_JERK_LIMITS,
    )

    # ==============================================
    # 3. 梯形速度
    # ==============================================

    trapezoidal = planner.movej(
        q_start=DEMO_Q_START,
        q_goal=DEMO_Q_GOAL,
        method="trapezoidal",
        dt=DEMO_DT,
        velocity_limits=DEMO_VELOCITY_LIMITS,
        acceleration_limits=DEMO_ACCELERATION_LIMITS,
    )

    # ==============================================
    # 4. S 曲线
    # ==============================================

    s_curve = planner.movej(
        q_start=DEMO_Q_START,
        q_goal=DEMO_Q_GOAL,
        method="s_curve",
        dt=DEMO_DT,
        velocity_limits=DEMO_VELOCITY_LIMITS,
        acceleration_limits=DEMO_ACCELERATION_LIMITS,
        jerk_limits=DEMO_JERK_LIMITS,
    )

    trajectories = {
        "Cubic": cubic,
        "Quintic": quintic,
        "Trapezoidal": trapezoidal,
        "S-Curve": s_curve,
    }

    # ==============================================
    # 5. 输出报告
    # ==============================================

    for trajectory in trajectories.values():

        print_report(
            trajectory
        )

    # ==============================================
    # 6. 绘制 S 曲线
    # ==============================================

    plot_trajectory(
        s_curve
    )


if __name__ == "__main__":
    main()
