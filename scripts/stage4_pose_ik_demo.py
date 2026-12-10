
from pathlib import Path
import sys

import numpy as np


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

from so101.model.pinocchio_model import (
    SO101PinocchioModel
)


# ==================================================
# 3. 主程序
# ==================================================

def main():

    robot = SO101PinocchioModel(
        URDF_PATH
    )

    # 起始关节配置
    q_start = np.deg2rad([
        0,
        -20,
        40,
        -20,
        0,
    ])

    # 已知可达的目标关节配置
    q_goal = np.deg2rad([
        5,
        -22,
        43,
        -21,
        3,
    ])

    # ==============================================
    # 1. 通过 FK 生成目标位姿
    # ==============================================

    target_pose = robot.forward_kinematics(
        q_goal
    )

    target_position = target_pose[
        "position"
    ]

    target_rotation = target_pose[
        "rotation"
    ]

    print("Target position:")

    print(target_position)

    print("\nTarget rotation:")

    print(target_rotation)

    # ==============================================
    # 2. 完整位姿 IK
    # ==============================================

    result = robot.inverse_kinematics_pose(

        target_position=target_position,

        target_rotation=target_rotation,

        q_init=q_start,

        max_iterations=500,

        position_tolerance=1e-4,

        orientation_tolerance=1e-3,

        damping=0.02,

        max_joint_step=0.10,

        orientation_length_scale=0.05,

    )

    # ==============================================
    # 3. 打印求解结果
    # ==============================================

    print("\n========== Full Pose IK ==========")

    print("Success:")

    print(result["success"])

    print("\nMessage:")

    print(result["message"])

    print("\nIterations:")

    print(result["iterations"])

    print("\nSolved joint configuration (deg):")

    print(np.rad2deg(result["q"]))

    print("\nPosition error (mm):")

    print(result["position_error"] * 1000)

    print("\nOrientation error (deg):")

    print(np.rad2deg(
        result["orientation_error"]
    ))

    print("\n==================================")

    # ==============================================
    # 4. 独立使用 FK 验证
    # ==============================================

    if result["success"]:

        solved_pose = robot.forward_kinematics(
            result["q"]
        )

        position_error = np.linalg.norm(
            solved_pose["position"]
            - target_position
        )

        rotation_error = np.linalg.norm(
            __import__("pinocchio").log3(
                target_rotation
                @ solved_pose["rotation"].T
            )
        )

        print("\nIndependent FK verification:")

        print("Position error (m):", position_error)

        print("Orientation error (rad):", rotation_error)

    else:

        print(
            "\nThe target pose was not fully satisfied."
        )


if __name__ == "__main__":
    main()
