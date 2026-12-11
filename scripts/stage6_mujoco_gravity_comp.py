
from pathlib import Path
import sys
import time

import numpy as np
import matplotlib.pyplot as plt

import mujoco
import mujoco.viewer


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
    SO101_MODEL_DIR,
    ARM_JOINT_NAMES,
)

# 此力矩控制场景包含腕部相机及支架，重力补偿需使用相同负载的 URDF。
URDF_PATH = SO101_MODEL_DIR / "so101_new_calib_camera.urdf"
MJCF_PATH = SO101_MODEL_DIR / "scene_gravity_comp.xml"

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
# 3. 实验参数
# ==================================================

SIMULATION_DURATION = 5.0

USE_GRAVITY_COMPENSATION = True

# 第一轮实验设置为 0，先验证纯重力补偿
DAMPING_COEFFICIENTS = np.zeros(5)

# 第二轮实验可以尝试：
# DAMPING_COEFFICIENTS = np.full(5, 0.05)

# 是否施加外部扰动力矩，仅用于仿真
ENABLE_DISTURBANCE = False

DISTURBANCE_TORQUE = 0.02

DISTURBANCE_START = 2.0

DISTURBANCE_END = 2.2


# ==================================================
# 4. 获取关节地址
# ==================================================

def get_joint_addresses(model):

    qpos_addresses = []

    dof_addresses = []

    for name in ARM_JOINT_NAMES:

        joint_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            name
        )

        if joint_id < 0:

            raise ValueError(
                f"Joint not found: {name}"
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
# 5. 获取五个力矩执行器
# ==================================================

def get_torque_actuators(model):

    actuator_ids = []

    for joint_name in ARM_JOINT_NAMES:

        actuator_name = (
            f"tau_{joint_name}"
        )

        actuator_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_ACTUATOR,
            actuator_name
        )

        if actuator_id < 0:

            raise ValueError(
                f"Actuator not found: {actuator_name}"
            )

        if (
            model.actuator_trntype[actuator_id]
            != mujoco.mjtTrn.mjTRN_JOINT
        ):

            raise ValueError(
                f"{actuator_name} is not a joint actuator"
            )

        gear = model.actuator_gear[
            actuator_id, 0
        ]

        if not np.isclose(gear, 1.0):

            raise ValueError(
                f"{actuator_name} must use gear=1"
            )

        actuator_ids.append(
            actuator_id
        )

    return np.asarray(
        actuator_ids,
        dtype=int
    )


# ==================================================
# 6. 绘制实验结果
# ==================================================

def plot_results(
    time_log,
    q_log,
    qd_log,
    tau_log,
    q_initial
):

    time_log = np.asarray(time_log)

    q_log = np.asarray(q_log)

    qd_log = np.asarray(qd_log)

    tau_log = np.asarray(tau_log)

    # ==============================================
    # 1. 关节位置变化
    # ==============================================

    fig, axes = plt.subplots(
        5,
        1,
        figsize=(11, 12),
        sharex=True
    )

    for i, ax in enumerate(axes):

        ax.plot(
            time_log,
            np.rad2deg(q_log[:, i]),
            label="Actual"
        )

        ax.axhline(
            np.rad2deg(q_initial[i]),
            linestyle="--",
            label="Initial"
        )

        ax.set_ylabel(
            f"Joint {i + 1} (deg)"
        )

        ax.grid(True)

        ax.legend()

    axes[-1].set_xlabel("Time (s)")

    plt.suptitle(
        "Gravity Compensation: Joint Position"
    )

    plt.tight_layout()

    # ==============================================
    # 2. 关节速度
    # ==============================================

    plt.figure(figsize=(11, 5))

    for i, name in enumerate(ARM_JOINT_NAMES):

        plt.plot(
            time_log,
            qd_log[:, i],
            label=name
        )

    plt.xlabel("Time (s)")

    plt.ylabel("Joint Velocity (rad/s)")

    plt.title("Gravity Compensation: Joint Velocity")

    plt.grid(True)

    plt.legend()

    plt.tight_layout()

    # ==============================================
    # 3. 补偿力矩
    # ==============================================

    plt.figure(figsize=(11, 5))

    for i, name in enumerate(ARM_JOINT_NAMES):

        plt.plot(
            time_log,
            tau_log[:, i],
            label=name
        )

    plt.xlabel("Time (s)")

    plt.ylabel("Torque (N.m)")

    plt.title("Gravity Compensation Torque")

    plt.grid(True)

    plt.legend()

    plt.tight_layout()

    plt.show()


# ==================================================
# 7. 主程序
# ==================================================

def main():

    # ==========================================
    # 1. 初始化 Pinocchio
    # ==========================================

    robot = SO101PinocchioModel(
        URDF_PATH
    )

    dynamics = SO101Dynamics(
        robot
    )

    # ==========================================
    # 2. 初始化 MuJoCo
    # ==========================================

    model = mujoco.MjModel.from_xml_path(
        str(MJCF_PATH)
    )

    data = mujoco.MjData(
        model
    )

    qpos_addresses, dof_addresses = (
        get_joint_addresses(model)
    )

    actuator_ids = get_torque_actuators(
        model
    )

    # ==========================================
    # 3. 初始化关节状态
    # ==========================================

    q_initial = DEMO_Q_START.copy()

    mujoco.mj_resetData(
        model,
        data
    )

    data.qpos[:] = model.qpos0

    data.qpos[
        qpos_addresses
    ] = q_initial

    data.qvel[:] = 0.0

    mujoco.mj_forward(
        model,
        data
    )

    # ==========================================
    # 4. 验证两套模型的重力方向
    # ==========================================

    tau_pin = dynamics.gravity(
        q_initial
    )

    tau_mujoco = data.qfrc_bias[
        dof_addresses
    ].copy()

    print("\n========== Gravity Verification ==========")

    print("Pinocchio:")

    print(tau_pin)

    print("\nMuJoCo:")

    print(tau_mujoco)

    print("\nDifference:")

    print(tau_pin - tau_mujoco)

    gravity_error = np.max(
        np.abs(tau_pin - tau_mujoco)
    )

    print("\nMaximum error:", gravity_error)

    # 第五阶段模型一致性已通过后，
    # 如果这里仍存在明显差异，应先排查模型，
    # 不要继续验证控制器。

    if not np.allclose(
        tau_pin,
        tau_mujoco,
        atol=1e-2,
        rtol=1e-2
    ):

        raise RuntimeError(
            "Pinocchio and MuJoCo gravity "
            "are inconsistent."
        )

    # ==========================================
    # 5. 日志
    # ==========================================

    time_log = []

    q_log = []

    qd_log = []

    tau_log = []

    # ==========================================
    # 6. 开始仿真
    # ==========================================

    with mujoco.viewer.launch_passive(
        model,
        data
    ) as viewer:

        while (
            viewer.is_running()
            and data.time < SIMULATION_DURATION
        ):

            step_start = time.perf_counter()

            with viewer.lock():

                # ----------------------------------
                # 当前关节状态
                # ----------------------------------

                q = data.qpos[
                    qpos_addresses
                ].copy()

                qd = data.qvel[
                    dof_addresses
                ].copy()

                # ----------------------------------
                # 计算重力补偿力矩
                # ----------------------------------

                tau_gravity = (
                    dynamics.gravity_compensation_torque(q)
                )

                if USE_GRAVITY_COMPENSATION:

                    tau_command = tau_gravity.copy()

                else:

                    tau_command = np.zeros(5)

                # ----------------------------------
                # 添加速度阻尼
                # ----------------------------------

                tau_damping = (
                    -DAMPING_COEFFICIENTS * qd
                )

                tau_command += tau_damping

                # ----------------------------------
                # 设置力矩执行器
                # ----------------------------------

                data.ctrl[
                    actuator_ids
                ] = tau_command

                # ----------------------------------
                # 外部扰动力矩
                # ----------------------------------

                data.qfrc_applied[:] = 0.0

                if (
                    ENABLE_DISTURBANCE
                    and DISTURBANCE_START
                    <= data.time
                    <= DISTURBANCE_END
                ):

                    data.qfrc_applied[
                        dof_addresses[2]
                    ] = DISTURBANCE_TORQUE

                # ----------------------------------
                # 执行动力学
                # ----------------------------------

                mujoco.mj_step(
                    model,
                    data
                )

                # ----------------------------------
                # 记录数据
                # ----------------------------------

                time_log.append(
                    data.time
                )

                q_log.append(
                    data.qpos[
                        qpos_addresses
                    ].copy()
                )

                qd_log.append(
                    data.qvel[
                        dof_addresses
                    ].copy()
                )

                tau_log.append(
                    tau_command.copy()
                )

            viewer.sync()

            # 按照仿真步长运行
            elapsed = (
                time.perf_counter() - step_start
            )

            remaining = (
                model.opt.timestep - elapsed
            )

            if remaining > 0:

                time.sleep(remaining)

    # ==========================================
    # 7. 绘制结果
    # ==========================================

    plot_results(
        time_log,
        q_log,
        qd_log,
        tau_log,
        q_initial
    )


if __name__ == "__main__":

    main()
