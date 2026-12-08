from pathlib import Path
import sys

# 获取项目根目录
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 将项目根目录添加到 Python 搜索路径
sys.path.insert(0, str(PROJECT_ROOT))

# 将 src 目录添加到 Python 搜索路径
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np
import pinocchio as pin

from config.robot_config import (
    URDF_PATH,
    ARM_JOINT_NAMES,
    GRIPPER_JOINT_NAME,
    END_EFFECTOR_FRAME,
)


def main():

    # 1. 加载模型
    model = pin.buildModelFromUrdf(
        str(URDF_PATH)
    )

    data = model.createData()

    # 2. 初始化完整机器人配置
    q = pin.neutral(model)

    # 3. 设置五个机械臂关节角度
    joint_angles_deg = [
        10,
        -20,
        30,
        -15,
        10,
    ]

    joint_angles_rad = np.deg2rad(
        joint_angles_deg
    )

    for name, angle in zip(
        ARM_JOINT_NAMES,
        joint_angles_rad
    ):

        joint_id = model.getJointId(name)

        joint = model.joints[joint_id]

        q[joint.idx_q] = angle

    # 4. 设置夹爪关节角度
    gripper_id = model.getJointId(
        GRIPPER_JOINT_NAME
    )

    gripper_joint = model.joints[gripper_id]

    q[gripper_joint.idx_q] = 0.0

    # 5. 计算正运动学
    pin.forwardKinematics(
        model,
        data,
        q
    )

    # 6. 更新 Frame
    pin.updateFramePlacements(
        model,
        data
    )

    # 7. 获取末端 Frame ID
    frame_id = model.getFrameId(
        END_EFFECTOR_FRAME
    )

    if frame_id >= len(model.frames):
        raise ValueError("End effector frame not found")

    # 8. 获取末端位姿
    pose = data.oMf[frame_id]

    position = pose.translation

    rotation = pose.rotation

    # 9. 输出结果
    print("Joint configuration (rad):")
    print(q)

    print("\nEnd-effector position (m):")
    print(position)

    print("\nEnd-effector rotation:")
    print(rotation)

    # 10. 构造齐次变换矩阵
    T = np.eye(4)

    T[:3, :3] = rotation

    T[:3, 3] = position

    print("\nHomogeneous transformation matrix:")
    print(T)


if __name__ == "__main__":
    main()