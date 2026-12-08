
from pathlib import Path
import sys

import numpy as np

# ==================================================
# 1. 配置 Python 搜索路径
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(PROJECT_ROOT)
)

sys.path.insert(
    0,
    str(PROJECT_ROOT / "src")
)

# ==================================================
# 2. 导入项目模块
# ==================================================

from config.robot_config import URDF_PATH

from so101.model.pinocchio_model import (
    SO101PinocchioModel
)


def main():

    # ==============================================
    # 实验一：加载模型
    # ==============================================

    robot = SO101PinocchioModel(
        URDF_PATH
    )

    robot.print_model_info()

    # ==============================================
    # 实验二：正运动学
    # ==============================================

    q_test = np.deg2rad([
        10,
        -20,
        30,
        -15,
        10
    ])

    fk_result = robot.forward_kinematics(
        q_test
    )

    position = fk_result["position"]

    rotation = fk_result["rotation"]

    print("\n========== Forward Kinematics ==========")

    print("Position:")
    print(position)

    print("\nRotation:")
    print(rotation)

    # 检查旋转矩阵是否合法
    rotation_error = np.linalg.norm(
        rotation.T @ rotation - np.eye(3)
    )

    determinant = np.linalg.det(rotation)

    print("\nRotation orthogonality error:")
    print(rotation_error)

    print("Rotation determinant:")
    print(determinant)

    assert rotation_error < 1e-8

    assert abs(determinant - 1.0) < 1e-8

    # ==============================================
    # 实验三：雅可比矩阵
    # ==============================================

    J = robot.compute_jacobian(
        q_test
    )

    J_position = J[:3, :]

    print("\n========== Jacobian ==========")

    print("Jacobian shape:", J.shape)

    print(J)

    assert J.shape == (6, 5)

    # ==============================================
    # 实验四：有限差分验证雅可比
    # ==============================================

    epsilon = 1e-6

    J_numerical = np.zeros((3, 5))

    for i in range(5):

        dq = np.zeros(5)

        dq[i] = epsilon

        p_plus = robot.forward_kinematics(
            q_test + dq
        )["position"]

        p_minus = robot.forward_kinematics(
            q_test - dq
        )["position"]

        J_numerical[:, i] = (
            p_plus - p_minus
        ) / (2.0 * epsilon)

    jacobian_error = np.max(
        np.abs(
            J_position - J_numerical
        )
    )

    print("\n========== Jacobian Validation ==========")

    print("Analytical Jacobian:")
    print(J_position)

    print("\nNumerical Jacobian:")
    print(J_numerical)

    print("\nMaximum absolute error:")
    print(jacobian_error)

    assert jacobian_error < 1e-5

    # ==============================================
    # 实验五：数值逆运动学
    # ==============================================

    # 设置一个已知的目标关节配置
    q_goal = np.deg2rad([
        15,
        -30,
        40,
        -20,
        10
    ])

    # 通过正运动学得到目标位置
    target_position = robot.forward_kinematics(
        q_goal
    )["position"]

    # 设置一个与目标姿态接近的初始配置
    q_init = q_goal + np.deg2rad([
        22,
        -26,
        27,
        -17,
        13
    ])

    print("\n========== Inverse Kinematics ==========")

    print("Target position:")
    print(target_position)

    ik_result = robot.inverse_kinematics_position(
        target_position=target_position,
        q_init=q_init,
        max_iterations=200,
        tolerance=1e-4,
        damping=0.02
    )

    print("\nIK success:")
    print(ik_result["success"])

    print("\nIK joint configuration (deg):")

    print(np.rad2deg(ik_result["q"]))

    print("\nFinal position:")

    print(ik_result["position"])

    print("\nPosition error (m):")

    print(ik_result["error"])

    print("\nIterations:")

    print(ik_result["iterations"])

    assert ik_result["success"]

    assert ik_result["error"] < 1e-4

    print("\n==========================================")
    print("ALL STAGE 2 TESTS PASSED!")
    print("==========================================")


if __name__ == "__main__":
    main()
