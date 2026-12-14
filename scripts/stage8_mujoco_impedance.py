from pathlib import Path
import sys

import numpy as np
import matplotlib.pyplot as plt

import mujoco
import mujoco.viewer

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(PROJECT_ROOT)
)

sys.path.insert(
    0,
    str(PROJECT_ROOT / "src")
)

from config.robot_config import (
    SO101_MODEL_DIR,
    ARM_JOINT_NAMES,
)

URDF_PATH = SO101_MODEL_DIR / "so101_new_calib_camera.urdf"
MJCF_PATH = SO101_MODEL_DIR / "scene_impedance.xml"

from config.motion_limits import (
    DEMO_Q_START,
)

from so101.model.pinocchio_model import (
    SO101PinocchioModel
)

from so101.control.impedance import (
    CartesianImpedance3D
)

from so101.control.torque_control import (
    compute_impedance_torque,
    limit_torque,
)

from so101.dynamics import SO101Dynamics

# ==================================================
# 1. 实验配置
# ==================================================

SIMULATION_DURATION = 5.0

ENABLE_NULLSPACE = True

BIAS_SOURCE = "pinocchio"

DLS_DAMPING = 0.03

# 末端最大偏移，仅用于实验安全保护
MAX_DISPLACEMENT = 0.04


# ==================================================
# 2. 外力输入
# ==================================================

def smooth_step(value):

    value = np.clip(
        value,
        0.0,
        1.0
    )

    return (
        3.0 * value ** 2
        - 2.0 * value ** 3
    )


def external_force_profile(t):

    # 1~2.5 秒施加 2N X 方向外力
    ramp_on = smooth_step(
        (t - 1.0) / 0.2
    )

    ramp_off = 1.0 - smooth_step(
        (t - 2.5) / 0.2
    )

    amplitude = (
        2.0
        * ramp_on
        * ramp_off
    )

    return np.array([
        amplitude,
        0.0,
        0.0
    ])


# ==================================================
# 3. 获取 MuJoCo 关节地址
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
        np.asarray(qpos_addresses),
        np.asarray(dof_addresses)
    )


# ==================================================
# 4. 获取力矩执行器限制
# ==================================================

def get_torque_actuators(model):
    actuator_ids = []
    for name in ARM_JOINT_NAMES:
        actuator = model.actuator(f"tau_{name}")
        if (actuator.trntype[0] != mujoco.mjtTrn.mjTRN_JOINT
                or actuator.trnid[0] != model.joint(name).id
                or actuator.gear[0] != 1.0):
            raise ValueError(f"Expected a direct joint motor for {name}")
        if not actuator.ctrllimited[0]:
            raise ValueError(f"Missing torque control limits for {name}")
        actuator_ids.append(actuator.id)

    return np.asarray(actuator_ids, dtype=int)


# ==================================================
# 5. 绘制实验结果
# ==================================================

def plot_results(log):

    t = np.asarray(
        log["time"]
    )

    position = np.asarray(
        log["position"]
    )

    force = np.asarray(
        log["external_force"]
    )

    control_force = np.asarray(
        log["control_force"]
    )

    torque = np.asarray(
        log["torque"]
    )

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(12, 12),
        sharex=True
    )

    # 外力
    axes[0].plot(
        t,
        force[:, 0],
        label="External Force X"
    )

    axes[0].set_ylabel(
        "Force (N)"
    )

    axes[0].legend()

    # 末端位置
    for i, label in enumerate(
        ["X", "Y", "Z"]
    ):

        axes[1].plot(
            t,
            position[:, i],
            label=label
        )

    axes[1].set_ylabel(
        "Position (m)"
    )

    axes[1].legend()

    # 阻抗控制力
    for i, label in enumerate(
        ["Fx", "Fy", "Fz"]
    ):

        axes[2].plot(
            t,
            control_force[:, i],
            label=label
        )

    axes[2].set_ylabel(
        "Control Force (N)"
    )

    axes[2].legend()

    # 关节力矩
    for i, name in enumerate(
        ARM_JOINT_NAMES
    ):

        axes[3].plot(
            t,
            torque[:, i],
            label=name
        )

    axes[3].set_ylabel(
        "Torque (Nm)"
    )

    axes[3].set_xlabel(
        "Time (s)"
    )

    axes[3].legend()

    for ax in axes:

        ax.grid(True)

    plt.tight_layout()

    plt.show()


# ==================================================
# 6. 主程序
# ==================================================

def main():

    # ==============================================
    # 1. 初始化 Pinocchio
    # ==============================================

    robot = SO101PinocchioModel(
        URDF_PATH
    )

    dynamics = SO101Dynamics(robot)

    # ==============================================
    # 2. 加载 MuJoCo
    # ==============================================

    model = mujoco.MjModel.from_xml_path(str(MJCF_PATH))

    data = mujoco.MjData(
        model
    )

    dt = model.opt.timestep

    qpos_addresses, dof_addresses = (
        get_joint_addresses(model)
    )

    actuator_ids = get_torque_actuators(model)
    ctrl_ranges = model.actuator_ctrlrange[actuator_ids]
    torque_limits = np.minimum(-ctrl_ranges[:, 0], ctrl_ranges[:, 1])

    # ==============================================
    # 3. 末端 Site
    # ==============================================

    ee_site_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_SITE,
        "ee_site"
    )

    if ee_site_id < 0:

        raise ValueError(
            "ee_site not found"
        )

    ee_body_id = model.site_bodyid[
        ee_site_id
    ]

    # ==============================================
    # 4. 初始化机械臂
    # ==============================================

    q_reference = np.asarray(
        DEMO_Q_START,
        dtype=float
    ).copy()

    mujoco.mj_resetData(
        model,
        data
    )

    data.qpos[:] = model.qpos0

    data.qpos[
        qpos_addresses
    ] = q_reference

    data.qvel[:] = 0.0

    mujoco.mj_forward(
        model,
        data
    )

    # ==============================================
    # 5. 获取初始末端位置
    # ==============================================

    x_initial = robot.forward_kinematics(q_reference)["position"]

    # ==============================================
    # 6. 检查 MuJoCo 和 Pinocchio 的末端位置
    # ==============================================

    x_mujoco = data.site_xpos[
        ee_site_id
    ].copy()

    position_difference = np.linalg.norm(
        x_initial - x_mujoco
    )

    print(
        "Initial EE position difference:",
        position_difference
    )

    if position_difference > 0.005:

        raise RuntimeError(
            "Pinocchio and MuJoCo EE positions differ by more than 5 mm. "
            "Check the EE frame and coordinate mapping."
        )

    # ==============================================
    # 7. 初始化阻抗控制器
    # ==============================================

    impedance = CartesianImpedance3D(

        stiffness = [40, 40, 50],

        damping = [8, 8, 10],

        max_force=5.0,

    )

    x_reference = x_initial.copy()

    # ==============================================
    # 8. 零空间参数
    # ==============================================

    nullspace_stiffness = np.array([
        0.3,
        0.3,
        0.2,
        0.1,
        0.05
    ])

    nullspace_damping = np.array([
        0.05,
        0.05,
        0.04,
        0.02,
        0.01
    ])

    if not ENABLE_NULLSPACE:

        nullspace_stiffness[:] = 0.0

        nullspace_damping[:] = 0.0

    # ==============================================
    # 9. 力矩变化率限制
    # ==============================================

    torque_rate_limit = np.full(
        5,
        20.0
    )

    previous_torque = np.zeros(5)

    # ==============================================
    # 10. 数据记录
    # ==============================================

    log = {

        "time": [],

        "position": [],

        "external_force": [],

        "control_force": [],

        "torque": [],

        "bias_error": [],

        "saturated": [],

    }

    # ==============================================
    # 11. 启动 MuJoCo
    # ==============================================

    with mujoco.viewer.launch_passive(
        model,
        data
    ) as viewer:

        while (
            viewer.is_running()
            and data.time < SIMULATION_DURATION
        ):

            # --------------------------------------
            # 更新 MuJoCo 状态
            # --------------------------------------

            mujoco.mj_forward(
                model,
                data
            )

            # --------------------------------------
            # 读取关节状态
            # --------------------------------------

            q = data.qpos[
                qpos_addresses
            ].copy()

            qd = data.qvel[
                dof_addresses
            ].copy()

            # --------------------------------------
            # Pinocchio FK 和 Jacobian
            # --------------------------------------

            x = robot.forward_kinematics(q)["position"]
            Jv = robot.compute_position_jacobian(q)
            xd = Jv @ qd

            # --------------------------------------
            # 末端位移安全检查
            # --------------------------------------

            displacement = np.linalg.norm(
                x - x_reference
            )

            if displacement > MAX_DISPLACEMENT:

                print(
                    "Cartesian displacement safety limit reached."
                )

                break

            # --------------------------------------
            # 计算阻抗控制力
            # --------------------------------------

            F_cmd = impedance.compute_force(

                x=x,

                xd=xd,

                x_ref=x_reference,

            )

            # --------------------------------------
            # Pinocchio 动力学补偿
            # --------------------------------------

            tau_bias_pin = dynamics.nonlinear_effects(q, qd)

            # MuJoCo 自身的动力学偏置
            tau_bias_mj = data.qfrc_bias[
                dof_addresses
            ].copy()

            # 记录两个动力学模型的差异
            bias_error = (
                tau_bias_pin - tau_bias_mj
            )

            # 初始阶段使用 MuJoCo 自身的 bias，
            # 先隔离验证阻抗控制算法。
            #
            # 完成 Pinocchio/MuJoCo 动力学一致性
            # 验证后，再切换 BIAS_SOURCE。

            if BIAS_SOURCE == "mujoco":

                tau_bias = tau_bias_mj

            elif BIAS_SOURCE == "pinocchio":

                tau_bias = tau_bias_pin

            else:

                raise ValueError(
                    "Invalid BIAS_SOURCE"
                )

            # --------------------------------------
            # 计算关节控制力矩
            # --------------------------------------

            (
                tau_command,
                tau_task,
                tau_null
            ) = compute_impedance_torque(

                jacobian=Jv,

                cartesian_force=F_cmd,

                bias_torque=tau_bias,

                q=q,

                qd=qd,

                q_reference=q_reference,

                nullspace_stiffness=nullspace_stiffness,

                nullspace_damping=nullspace_damping,

                dls_damping=DLS_DAMPING,

            )

            # --------------------------------------
            # 力矩限制
            # --------------------------------------

            (
                tau_command,
                was_saturated
            ) = limit_torque(

                torque=tau_command,

                previous_torque=previous_torque,

                torque_limit=torque_limits,

                torque_rate_limit=torque_rate_limit,

                dt=dt,

            )

            previous_torque = (
                tau_command.copy()
            )

            # --------------------------------------
            # 设置关节控制力矩
            # --------------------------------------

            data.ctrl[actuator_ids] = tau_command
            data.qfrc_applied[:] = 0.0

            # --------------------------------------
            # 施加外部扰动力
            # --------------------------------------

            external_force = (
                external_force_profile(
                    data.time
                )
            )

            force_point = data.site_xpos[
                ee_site_id
            ].copy()

            mujoco.mj_applyFT(

                model,

                data,

                external_force,

                np.zeros(3),

                force_point,

                ee_body_id,

                data.qfrc_applied,

            )

            # --------------------------------------
            # 更新仿真
            # --------------------------------------

            mujoco.mj_step(
                model,
                data
            )

            # --------------------------------------
            # 数据记录
            # --------------------------------------

            log["time"].append(
                data.time
            )

            log["position"].append(
                x.copy()
            )

            log["external_force"].append(
                external_force.copy()
            )

            log["control_force"].append(
                F_cmd.copy()
            )

            log["torque"].append(
                tau_command.copy()
            )

            log["bias_error"].append(
                bias_error.copy()
            )

            log["saturated"].append(
                was_saturated
            )

            viewer.sync()

    # ==============================================
    # 12. 绘制结果
    # ==============================================

    plot_results(log)

    print(
        "Torque saturation ratio:",
        np.mean(log["saturated"])
    )

    print(
        "Maximum Pinocchio/MuJoCo bias error:",
        np.max(
            np.abs(log["bias_error"])
        )
    )


if __name__ == "__main__":

    main()