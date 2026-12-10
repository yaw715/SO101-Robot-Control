
from pathlib import Path
import sys

import numpy as np
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))


from config.robot_config import URDF_PATH

from config.motion_limits import DEMO_Q_START

from so101.model.pinocchio_model import (
    SO101PinocchioModel
)

from so101.dynamics import (
    SO101Dynamics
)


def main():

    robot = SO101PinocchioModel(
        URDF_PATH
    )

    dynamics = SO101Dynamics(
        robot
    )

    # ==========================================
    # 1. 选择关节状态
    # ==========================================

    q = DEMO_Q_START.copy()

    qd = np.deg2rad([
        10,
        -5,
        8,
        3,
        -2,
    ])

    qdd = np.deg2rad([
        5,
        2,
        -3,
        1,
        0,
    ])

    # ==========================================
    # 2. 计算动力学量
    # ==========================================

    M = dynamics.mass_matrix(q)

    gravity = dynamics.gravity(q)

    nle = dynamics.nonlinear_effects(
        q,
        qd
    )

    coriolis_centrifugal = (
        nle - gravity
    )

    tau = dynamics.inverse_dynamics(
        q,
        qd,
        qdd
    )

    # ==========================================
    # 3. 打印结果
    # ==========================================

    print("\n========== Mass Matrix ==========")

    print(M)

    print("\n========== Gravity ==========")

    print(gravity)

    print("\n========== Coriolis + Centrifugal ==========")

    print(coriolis_centrifugal)

    print("\n========== Nonlinear Effects ==========")

    print(nle)

    print("\n========== Inverse Dynamics ==========")

    print(tau)

    # ==========================================
    # 4. 验证动力学方程
    # ==========================================

    tau_check = (
        M @ qdd + nle
    )

    print("\n========== Dynamics Verification ==========")

    print("RNEA torque:")

    print(tau)

    print("\nM*qdd + NLE:")

    print(tau_check)

    print("\nDifference:")

    print(tau - tau_check)

    assert np.allclose(
        tau,
        tau_check,
        atol=1e-7,
        rtol=1e-7
    )

    # ==========================================
    # 5. 检查质量矩阵
    # ==========================================

    eigenvalues = np.linalg.eigvalsh(
        M
    )

    print("\nMass matrix eigenvalues:")

    print(eigenvalues)

    assert np.all(
        eigenvalues > 0
    )

    print("\nDynamics verification passed!")

    # ==========================================
    # 6. 绘制动力学分量
    # ==========================================

    joint_indices = np.arange(1, 6)

    width = 0.25

    plt.figure(figsize=(11, 6))

    plt.bar(
        joint_indices - width,
        gravity,
        width,
        label="Gravity"
    )

    plt.bar(
        joint_indices,
        coriolis_centrifugal,
        width,
        label="Coriolis + Centrifugal"
    )

    plt.bar(
        joint_indices + width,
        tau,
        width,
        label="Inverse Dynamics"
    )

    plt.xlabel("Joint Index")

    plt.ylabel("Generalized Force (Nm)")

    plt.title("SO101 Dynamics Components")

    plt.xticks(joint_indices)

    plt.grid(axis="y")

    plt.legend()

    plt.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()
