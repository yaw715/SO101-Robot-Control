
from pathlib import Path
import sys
import time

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
MJCF_PATH = SO101_MODEL_DIR / "scene_admittance.xml"

from config.motion_limits import (
    DEMO_Q_START,
)

from so101.model.pinocchio_model import (
    SO101PinocchioModel
)

from so101.control.admittance import (
    Admittance3D
)

from so101.control.differential_ik import (
    admittance_to_joint_velocity
)


# ==================================================
# 1. 实验配置
# ==================================================

SIMULATION_DURATION = 6.0

# DLS 参数
DLS_DAMPING = 0.05

CARTESIAN_KP = 4.0

NULLSPACE_GAIN = 0.2

MAX_JOINT_VELOCITY = 0.25

# 关节限位安全边界
JOINT_LIMIT_MARGIN = np.deg2rad(3.0)

# 外力实验
FORCE_AMPLITUDE = 1.0


# ==================================================
# 2. 外力输入
# ==================================================

def external_force_profile(t):
    """
    生成已知的仿真外力。

    1~3 秒：
        X 方向 1 N。

    3~4 秒：
        Y 方向 -1 N。

    其他时间：
        无外力。
    """

    force = np.zeros(3)

    if 1.0 <= t < 3.0:

        force[0] = FORCE_AMPLITUDE

    elif 3.0 <= t < 4.0:

        force[1] = -FORCE_AMPLITUDE

    return force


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
        np.asarray(qpos_addresses, dtype=int),
        np.asarray(dof_addresses, dtype=int)
    )


# ==================================================
# 4. 获取位置执行器
# ==================================================

def get_position_actuators(model):

    actuator_ids = []

    for name in ARM_JOINT_NAMES:

        actuator_name = name

        actuator_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_ACTUATOR,
            actuator_name
        )

        if actuator_id < 0:

            raise ValueError(
                f"Position actuator not found: {actuator_name}"
            )

        if (
            model.actuator_trntype[actuator_id]
            != mujoco.mjtTrn.mjTRN_JOINT
        ):

            raise ValueError(
                f"{actuator_name} is not a joint actuator"
            )

        actuator_ids.append(
            actuator_id
        )

    return np.asarray(
        actuator_ids,
        dtype=int
    )


# ==================================================
# 5. 绘制结果
# ==================================================

def plot_results(log):

    t = np.asarray(log["time"])

    force = np.asarray(log["force"])

    x = np.asarray(log["position"])

    xd = np.asarray(log["velocity"])

    q = np.asarray(log["joint_position"])

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(12, 12),
        sharex=True
    )

    # 外力
    for i, label in enumerate(["Fx", "Fy", "Fz"]):

        axes[0].plot(
            t,
            force[:, i],
            label=label
        )

    axes[0].set_ylabel("Force (N)")

    axes[0].legend()

    # 末端位置
    for i, label in enumerate(["X", "Y", "Z"]):

        axes[1].plot(
            t,
            x[:, i],
            label=label
        )

    axes[1].set_ylabel("Position (m)")

    axes[1].legend()

    # 末端速度
    for i, label in enumerate(["X", "Y", "Z"]):

        axes[2].plot(
            t,
            xd[:, i],
            label=label
        )

    axes[2].set_ylabel("Velocity (m/s)")

    axes[2].legend()

    # 关节位置
    for i, name in enumerate(ARM_JOINT_NAMES):

        axes[3].plot(
            t,
            np.rad2deg(q[:, i]),
            label=name
        )

    axes[3].set_ylabel("Joint Position (deg)")

    axes[3].set_xlabel("Time (s)")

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
    # 1. 加载 Pinocchio
    # ==============================================

    robot = SO101PinocchioModel(URDF_PATH)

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

    actuator_ids = get_position_actuators(
        model
    )

    # ==============================================
    # 3. 获取末端 Site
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

    q_reference = DEMO_Q_START.copy()

    q_command = q_reference.copy()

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
    # 5. 初始化导纳控制器
    # ==============================================

    x_initial = robot.forward_kinematics(q_reference)["position"]

    dt = model.opt.timestep

    admittance = Admittance3D(

        mass=[1.0, 1.0, 1.0],

        damping=[25.0, 25.0, 25.0],

        stiffness=[0.0, 0.0, 0.0],

        dt=dt,

        x0=x_initial,

        force_deadband=0.15,

        force_filter_time=0.03,

        max_force=3.0,

        max_acceleration=0.5,

        max_velocity=0.04,

        max_displacement=0.08,

    )

    # ==============================================
    # 6. 获取关节限位
    # ==============================================

    q_min, q_max = robot.get_joint_limits()

    # ==============================================
    # 7. 数据日志
    # ==============================================

    log = {

        "time": [],

        "force": [],

        "position": [],

        "velocity": [],

        "joint_position": [],

    }

    # ==============================================
    # 8. 启动仿真
    # ==============================================

    with mujoco.viewer.launch_passive(
        model,
        data
    ) as viewer:

        while (
            viewer.is_running()
            and data.time < SIMULATION_DURATION
        ):

            start = time.perf_counter()

            # --------------------------------------
            # 当前关节状态
            # --------------------------------------

            q = data.qpos[
                qpos_addresses
            ].copy()

            # --------------------------------------
            # 当前末端位置
            # --------------------------------------

            x_actual = robot.forward_kinematics(q)["position"]

            # --------------------------------------
            # 获取外部作用力
            # --------------------------------------

            force = external_force_profile(
                data.time
            )

            # --------------------------------------
            # 导纳控制器
            # --------------------------------------

            x_des, xd_des, xdd_des, force_filtered = (
                admittance.step(force)
            )

            # --------------------------------------
            # 计算位置误差
            # --------------------------------------

            position_error = (
                x_des - x_actual
            )

            # --------------------------------------
            # 计算末端平移雅可比
            # --------------------------------------

            Jv = robot.compute_position_jacobian(q)

            # --------------------------------------
            # DLS 微分逆运动学
            # --------------------------------------

            qd_command = admittance_to_joint_velocity(

                jacobian=Jv,

                desired_cartesian_velocity=xd_des,

                cartesian_position_error=position_error,

                q=q,

                q_reference=q_reference,

                cartesian_kp=CARTESIAN_KP,

                nullspace_gain=NULLSPACE_GAIN,

                damping=DLS_DAMPING,

                max_joint_velocity=MAX_JOINT_VELOCITY,

            )

            # --------------------------------------
            # 积分得到关节位置命令
            # --------------------------------------

            q_command += (
                qd_command * dt
            )

            # --------------------------------------
            # 关节限位
            # --------------------------------------

            q_command = np.clip(

                q_command,

                q_min + JOINT_LIMIT_MARGIN,

                q_max - JOINT_LIMIT_MARGIN,

            )

            # --------------------------------------
            # 发送位置控制指令
            # --------------------------------------

            data.ctrl[
                actuator_ids
            ] = q_command

            # --------------------------------------
            # 对末端施加仿真外力
            # --------------------------------------

            data.qfrc_applied[:] = 0.0

            force_point = data.site_xpos[
                ee_site_id
            ].copy()

            mujoco.mj_applyFT(

                model,

                data,

                force_filtered,

                np.zeros(3),

                force_point,

                ee_body_id,

                data.qfrc_applied,

            )

            # --------------------------------------
            # 更新物理仿真
            # --------------------------------------

            mujoco.mj_step(
                model,
                data
            )

            # --------------------------------------
            # 记录数据
            # --------------------------------------

            log["time"].append(
                data.time
            )

            log["force"].append(
                force_filtered.copy()
            )

            log["position"].append(
                x_actual.copy()
            )

            log["velocity"].append(
                xd_des.copy()
            )

            log["joint_position"].append(
                q.copy()
            )

            viewer.sync()

            # --------------------------------------
            # 实时运行节奏
            # --------------------------------------

            elapsed = (
                time.perf_counter() - start
            )

            remaining = dt - elapsed

            if remaining > 0:

                time.sleep(remaining)

    # ==============================================
    # 9. 绘制结果
    # ==============================================

    plot_results(log)


if __name__ == "__main__":

    main()
