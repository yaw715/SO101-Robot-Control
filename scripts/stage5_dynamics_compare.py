
from pathlib import Path
import sys

import numpy as np
import mujoco
import pinocchio as pin


PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))


from config.robot_config import (
    URDF_PATH,
    MJCF_PATH,
    ARM_JOINT_NAMES,
)

from config.motion_limits import DEMO_Q_START

from so101.model.pinocchio_model import (
    SO101PinocchioModel
)

from so101.dynamics import (
    SO101Dynamics
)


# ==================================================
# 1. 获取 MuJoCo 关节地址
# ==================================================

def get_joint_addresses(model):

    qpos_addresses = []

    dof_addresses = []

    for joint_name in ARM_JOINT_NAMES:

        joint_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            joint_name
        )

        if joint_id < 0:

            raise ValueError(
                f"Joint not found: {joint_name}"
            )

        if (
            model.jnt_type[joint_id]
            != mujoco.mjtJoint.mjJNT_HINGE
        ):

            raise ValueError(
                f"Expected hinge joint: {joint_name}"
            )

        qpos_addresses.append(
            model.jnt_qposadr[joint_id]
        )

        dof_addresses.append(
            model.jnt_dofadr[joint_id]
        )

    return (
        np.asarray(qpos_addresses, dtype=int),
        np.asarray(dof_addresses, dtype=int)
    )


# ==================================================
# 2. 计算误差
# ==================================================

def calculate_relative_error(
    a,
    b
):

    numerator = np.linalg.norm(
        a - b
    )

    denominator = max(
        np.linalg.norm(a),
        np.linalg.norm(b),
        1e-12
    )

    return numerator / denominator


def print_comparison(
    name,
    pin_value,
    mujoco_value
):

    difference = (
        pin_value - mujoco_value
    )

    relative_error = calculate_relative_error(
        pin_value,
        mujoco_value
    )

    max_error = np.max(
        np.abs(difference)
    )

    print(f"\n========== {name} ==========")

    print("Pinocchio:")

    print(pin_value)

    print("\nMuJoCo:")

    print(mujoco_value)

    print("\nDifference:")

    print(difference)

    print("\nMaximum absolute error:")

    print(max_error)

    print("\nRelative error:")

    print(relative_error)


# ==================================================
# 3. 主程序
# ==================================================

def main():

    # ==============================================
    # 1. 加载 Pinocchio
    # ==============================================

    robot = SO101PinocchioModel(
        URDF_PATH
    )

    dynamics = SO101Dynamics(
        robot
    )

    # ==============================================
    # 2. 加载 MuJoCo
    # ==============================================

    model = mujoco.MjModel.from_xml_path(
        str(MJCF_PATH)
    )

    data = mujoco.MjData(
        model
    )

    qpos_addresses, dof_addresses = (
        get_joint_addresses(model)
    )

    # ==============================================
    # 3. 设置相同的机器人状态
    # ==============================================

    q = DEMO_Q_START.copy()

    qd = np.deg2rad([
        10,
        -5,
        8,
        3,
        -2,
    ])

    # ==============================================
    # 4. Pinocchio 动力学计算
    # ==============================================

    M_pin = dynamics.mass_matrix(q)

    gravity_pin = dynamics.gravity(q)

    nle_pin = dynamics.nonlinear_effects(
        q,
        qd
    )

    # ==============================================
    # 5. MuJoCo 初始化
    # ==============================================

    mujoco.mj_resetData(
        model,
        data
    )

    data.qpos[:] = model.qpos0

    data.qpos[qpos_addresses] = q

    data.qvel[:] = 0.0

    mujoco.mj_forward(
        model,
        data
    )

    # ==============================================
    # 6. MuJoCo 质量矩阵
    # ==============================================

    M_full = np.zeros(
        (model.nv, model.nv),
        dtype=np.float64
    )

    # 新版 MuJoCo API（3.10.0 及以后）
    mujoco.mj_fullM(
        model,
        data,
        M_full
    )

    # 提取五个机械臂关节对应的质量矩阵
    M_mujoco = M_full[
        np.ix_(
            dof_addresses,
            dof_addresses
        )
    ]

    # ==============================================
    # 7. MuJoCo 重力项
    # ==============================================

    # qvel = 0，因此 qfrc_bias 只剩重力项
    gravity_mujoco = data.qfrc_bias[
        dof_addresses
    ].copy()

    # ==============================================
    # 8. MuJoCo 非线性动力学项
    # ==============================================

    data.qvel[dof_addresses] = qd

    mujoco.mj_forward(
        model,
        data
    )

    nle_mujoco = data.qfrc_bias[
        dof_addresses
    ].copy()

    # ==============================================
    # 9. 输出模型参数
    # ==============================================

    print("\n========== Model Settings ==========")

    print("MuJoCo gravity:")

    print(model.opt.gravity)

    print("Pinocchio gravity:")

    print(robot.model.gravity.linear)

    print("MuJoCo armature:")

    print(model.dof_armature[dof_addresses])

    print("====================================")

    # ==============================================
    # 10. 交叉验证
    # ==============================================

    print_comparison(
        "Mass Matrix",
        M_pin,
        M_mujoco
    )

    print_comparison(
        "Gravity",
        gravity_pin,
        gravity_mujoco
    )

    print_comparison(
        "Nonlinear Effects",
        nle_pin,
        nle_mujoco
    )


if __name__ == "__main__":
    main()
