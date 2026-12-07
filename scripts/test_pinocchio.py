
from pathlib import Path

import numpy as np
import pinocchio as pin


# 项目根目录
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# SO-101 官方模型目录
SO101_MODEL_DIR = (
    PROJECT_ROOT
    / "third_party"
    / "SO-ARM100"
    / "Simulation"
    / "SO101"
)

# URDF 路径
URDF_PATH = SO101_MODEL_DIR / "so101_new_calib.urdf"


def main():

    # 检查文件是否存在
    if not URDF_PATH.exists():
        raise FileNotFoundError(
            f"URDF not found: {URDF_PATH}"
        )

    print("Loading SO-101 URDF...")

    # 从 URDF 构建 Pinocchio 机器人模型
    robot_model = pin.buildModelFromUrdf(
        str(URDF_PATH)
    )

    # 创建模型计算数据
    robot_data = robot_model.createData()

    print("\nModel loaded successfully!")

    # 输出模型基本信息
    print("--------------------------------")
    print("Model name:", robot_model.name)
    print("Number of joints:", robot_model.njoints)
    print("Number of q:", robot_model.nq)
    print("Number of v:", robot_model.nv)
    print("--------------------------------")

    # 输出每个关节的信息
    print("\nJoint information:")

    for joint_id in range(1, robot_model.njoints):

        joint_name = robot_model.names[joint_id]

        joint_model = robot_model.joints[joint_id]

        print(
            f"ID: {joint_id:2d} | "
            f"Name: {joint_name:20s} | "
            f"idx_q: {joint_model.idx_q:2d} | "
            f"nq: {joint_model.nq} | "
            f"idx_v: {joint_model.idx_v:2d} | "
            f"nv: {joint_model.nv}"
        )

    # 初始化关节配置
    q = pin.neutral(robot_model)

    print("\nNeutral configuration:")
    print(q)

    # 正运动学
    pin.forwardKinematics(
        robot_model,
        robot_data,
        q
    )

    # 更新所有 Frame 的位姿
    pin.updateFramePlacements(
        robot_model,
        robot_data
    )

    # 获取末端 Frame
    frame_name = "gripper_frame_link"

    frame_id = robot_model.getFrameId(
        frame_name
    )

    if frame_id >= len(robot_model.frames):
        raise ValueError(
            f"Frame not found: {frame_name}"
        )

    # 读取末端位姿
    end_effector_pose = robot_data.oMf[frame_id]

    print("\nEnd-effector position:")
    print(end_effector_pose.translation)

    print("\nEnd-effector rotation:")
    print(end_effector_pose.rotation)


if __name__ == "__main__":
    main()
