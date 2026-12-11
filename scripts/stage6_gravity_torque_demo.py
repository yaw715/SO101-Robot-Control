
from pathlib import Path
import sys

import numpy as np
import matplotlib.pyplot as plt


# ==================================================
# 1. 项目路径
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))


# ==================================================
# 2. 项目模块
# ==================================================

from config.robot_config import (
    URDF_PATH,
    ARM_JOINT_NAMES,
)

from config.motion_limits import (
    DEMO_Q_START,
)

from so101.model.pinocchio_model import (
    SO101PinocchioModel
)

from so101.dynamics import (
    SO101Dynamics
)


# ==================================================
# 3. 构造实验姿态
# ==================================================

def create_test_configurations(q_start):

    configurations = {}

    configurations["base"] = q_start.copy()

    configurations["shoulder_plus"] = (
        q_start
        + np.deg2rad([
            0, 5, -5, 0, 0
        ])
    )

    configurations["shoulder_minus"] = (
        q_start
        + np.deg2rad([
            0, -5, 5, 0, 0
        ])
    )

    configurations["wrist_plus"] = (
        q_start
        + np.deg2rad([
            0, 0, 0, 5, 0
        ])
    )

    configurations["wrist_minus"] = (
        q_start
        + np.deg2rad([
            0, 0, 0, -5, 0
        ])
    )

    return configurations


# ==================================================
# 4. 主程序
# ==================================================

def main():

    robot = SO101PinocchioModel(
        URDF_PATH
    )

    dynamics = SO101Dynamics(
        robot
    )

    configurations = create_test_configurations(
        DEMO_Q_START
    )

    gravity_results = {}

    # ==============================================
    # 1. 遍历不同关节姿态
    # ==============================================

    for name, q in configurations.items():

        # 检查关节限位
        if np.any(q < robot.lower_limits):

            raise ValueError(
                f"{name} exceeds lower joint limits"
            )

        if np.any(q > robot.upper_limits):

            raise ValueError(
                f"{name} exceeds upper joint limits"
            )

        # 计算重力补偿力矩
        tau_g = dynamics.gravity_compensation_torque(
            q
        )

        # RNEA 验证
        tau_rnea = dynamics.gravity_from_rnea(
            q
        )

        # 两种算法应该一致
        assert np.allclose(
            tau_g,
            tau_rnea,
            atol=1e-8,
            rtol=1e-8
        )

        gravity_results[name] = tau_g

        # ==========================================
        # 输出结果
        # ==========================================

        print("\n================================")

        print("Configuration:", name)

        print("\nJoint Position (deg):")

        print(np.rad2deg(q))

        print("\nGravity Compensation Torque (N.m):")

        print(tau_g)

        print("\nMaximum Absolute Torque (N.m):")

        print(np.max(np.abs(tau_g)))

    # ==============================================
    # 2. 绘制不同姿态的重力矩
    # ==============================================

    labels = list(
        gravity_results.keys()
    )

    values = np.array([
        gravity_results[name]
        for name in labels
    ])

    joint_indices = np.arange(5)

    width = 0.15

    plt.figure(figsize=(12, 6))

    for i, name in enumerate(labels):

        plt.bar(
            joint_indices
            + (i - len(labels) / 2) * width,

            values[i],

            width,

            label=name
        )

    plt.xticks(
        joint_indices,
        ARM_JOINT_NAMES
    )

    plt.xlabel("Joint")

    plt.ylabel("Gravity Torque (N.m)")

    plt.title(
        "SO101 Gravity Compensation Torque"
    )

    plt.grid(axis="y")

    plt.legend()

    plt.tight_layout()

    plt.show()

    # ==============================================
    # 3. 绘制绝对重力矩
    # ==============================================

    plt.figure(figsize=(12, 5))

    for i, name in enumerate(ARM_JOINT_NAMES):

        plt.plot(
            labels,
            np.abs(values[:, i]),
            marker="o",
            label=name
        )

    plt.ylabel("|Gravity Torque| (N.m)")

    plt.xlabel("Configuration")

    plt.title(
        "Absolute Gravity Torque Comparison"
    )

    plt.grid(True)

    plt.legend()

    plt.tight_layout()

    plt.show()


if __name__ == "__main__":

    main()
