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
    END_EFFECTOR_FRAME,
)


def main():

    # 加载机器人模型
    model = pin.buildModelFromUrdf(
        str(URDF_PATH)
    )

    data = model.createData()

    # 初始化配置
    q = pin.neutral(model)

    # 设置测试姿态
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

    arm_velocity_indices = []

    for name, angle in zip(
        ARM_JOINT_NAMES,
        joint_angles_rad
    ):

        joint_id = model.getJointId(name)

        joint = model.joints[joint_id]

        q[joint.idx_q] = angle

        arm_velocity_indices.append(
            joint.idx_v
        )

    # 获取末端 Frame
    frame_id = model.getFrameId(
        END_EFFECTOR_FRAME
    )

    # 计算完整雅可比矩阵
    J_full = pin.computeFrameJacobian(
        model,
        data,
        q,
        frame_id,
        pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
    )

    # 只提取五个机械臂关节
    J = J_full[:, arm_velocity_indices]

    # 提取位置雅可比
    J_position = J[:3, :]

    # 提取角速度雅可比
    J_rotation = J[3:, :]

    print("Full Jacobian:")
    print(J_full)

    print("\nArm Jacobian shape:")
    print(J.shape)

    print("\nPosition Jacobian:")
    print(J_position)

    print("\nAngular Jacobian:")
    print(J_rotation)

    joint_velocity = np.array([
        0.1,
        0.1,
        0.1,
        0.1,
        0.1,
    ])

    end_effector_velocity = (
        J @ joint_velocity
    )

    print("\nend_effector_velocity:")
    print(end_effector_velocity)


if __name__ == "__main__":
    main()