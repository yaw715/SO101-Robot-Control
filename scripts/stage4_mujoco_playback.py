
from pathlib import Path
import sys
import time

import numpy as np
import mujoco
import mujoco.viewer


# ==================================================
# 1. 项目路径
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT))

sys.path.insert(0, str(PROJECT_ROOT / "src"))


# ==================================================
# 2. 导入项目模块
# ==================================================

from config.robot_config import (
    URDF_PATH,
    MJCF_PATH,
    ARM_JOINT_NAMES,
)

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
# 3. 选择运动模式
# ==================================================

COMMAND = "MoveL_POSE"

# 可选：
# COMMAND = "MoveJ"
# COMMAND = "MoveL"
# COMMAND = "MoveL_POSE"

# ==================================================
# 4. 创建轨迹
# ==================================================

def create_trajectory(robot, planner):

    if COMMAND == "MoveJ":

        trajectory = planner.movej(

            q_start=DEMO_Q_START,

            q_goal=DEMO_Q_GOAL,

            method="s_curve",

            dt=DEMO_DT,

            velocity_limits=DEMO_VELOCITY_LIMITS,

            acceleration_limits=DEMO_ACCELERATION_LIMITS,

            jerk_limits=DEMO_JERK_LIMITS,

        )

    elif COMMAND == "MoveL":

        # q_start = np.deg2rad([
        #     0,
        #     -20,
        #     40,
        #     -20,
        #     0,
        # ])

        # q_goal_hint = np.deg2rad([
        #     5,
        #     -22,
        #     43,
        #     -21,
        #     3,
        # ])

        q_start=DEMO_Q_START
        q_goal_hint=DEMO_Q_GOAL

        # 生成目标 XYZ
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

        )

    elif COMMAND == "MoveL_POSE":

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

        target_pose = robot.forward_kinematics(
            q_goal_hint
        )

        trajectory = planner.movel_pose(

            q_start=q_start,

            target_position=target_pose["position"],

            target_rotation=target_pose["rotation"],

            dt=0.01,

            joint_velocity_limits=DEMO_VELOCITY_LIMITS,

            joint_acceleration_limits=DEMO_ACCELERATION_LIMITS,

            joint_jerk_limits=DEMO_JERK_LIMITS,

        )

    else:

        raise ValueError(
            f"Unsupported command: {COMMAND}"
        )

    return trajectory


# ==================================================
# 5. 获取 MuJoCo 关节 qpos 索引
# ==================================================

def get_joint_qpos_addresses(model):

    addresses = []

    for joint_name in ARM_JOINT_NAMES:

        joint_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            joint_name
        )

        if joint_id < 0:

            raise ValueError(
                f"MuJoCo joint not found: {joint_name}"
            )

        if model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_HINGE:

            raise ValueError(
                f"Unexpected joint type: {joint_name}"
            )

        addresses.append(
            model.jnt_qposadr[joint_id]
        )

    return np.asarray(
        addresses,
        dtype=int
    )


# ==================================================
# 6. 根据时间获取关节目标位置
# ==================================================

def interpolate_joint_position(
    trajectory,
    current_time
):

    q_current = np.array([

        np.interp(
            current_time,
            trajectory.t,
            trajectory.q[:, i]
        )

        for i in range(len(ARM_JOINT_NAMES))

    ])

    return q_current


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

    planner = SO101MotionPlanner(
        robot
    )

    # ==============================================
    # 2. 生成运动轨迹
    # ==============================================

    trajectory = create_trajectory(
        robot,
        planner
    )

    print("Command:", COMMAND)

    print("Trajectory duration:", trajectory.duration)

    print("Number of samples:", len(trajectory.t))

    # ==============================================
    # 3. 加载 MuJoCo
    # ==============================================

    model = mujoco.MjModel.from_xml_path(
        str(MJCF_PATH)
    )

    data = mujoco.MjData(
        model
    )

    qpos_addresses = get_joint_qpos_addresses(
        model
    )

    # ==============================================
    # 4. 初始化机械臂
    # ==============================================

    mujoco.mj_resetData(
        model,
        data
    )

    data.qpos[qpos_addresses] = trajectory.q[0]

    mujoco.mj_forward(
        model,
        data
    )

    # ==============================================
    # 5. 启动 Viewer
    # ==============================================

    print("\nLaunching MuJoCo Viewer...")

    with mujoco.viewer.launch_passive(
        model,
        data
    ) as viewer:

        start_time = time.perf_counter()

        while viewer.is_running():

            elapsed = (
                time.perf_counter()
                - start_time
            )

            # 轨迹结束后停留在终点
            elapsed = min(
                elapsed,
                trajectory.duration
            )

            # 获取当前时刻的关节目标
            q_current = interpolate_joint_position(
                trajectory,
                elapsed
            )

            # 更新关节位置
            data.qpos[qpos_addresses] = q_current

            # 更新运动学
            mujoco.mj_forward(
                model,
                data
            )

            # 更新显示
            viewer.sync()

            time.sleep(0.005)


if __name__ == "__main__":
    main()
