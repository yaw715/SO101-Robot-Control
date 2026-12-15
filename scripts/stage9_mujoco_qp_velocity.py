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
MJCF_PATH = SO101_MODEL_DIR / "scene_admittance.xml"

from config.motion_limits import (
    DEMO_Q_START,
)

from so101.model.pinocchio_model import (
    SO101PinocchioModel
)

from so101.control.qp.velocity_qp import (
    solve_velocity_qp,
    singularity_speed_scale,
)


# ==================================================
# 1. 实验配置
# ==================================================

CONTROL_DT = 0.01

SIMULATION_DURATION = 10.0

MAX_TASK_SPEED = 0.04


# ==================================================
# 2. 生成期望末端轨迹
# ==================================================

def desired_cartesian_trajectory(
    t,
    x_initial
):

    omega_x = 2.0 * np.pi * 0.2

    omega_y = 2.0 * np.pi * 0.15

    amplitude_x = 0.015

    amplitude_y = 0.010

    x_ref = x_initial.copy()

    x_ref[0] += (
        amplitude_x
        * np.sin(omega_x * t)
    )

    x_ref[1] += (
        amplitude_y
        * np.sin(omega_y * t)
    )

    xd_ref = np.array([

        amplitude_x
        * omega_x
        * np.cos(omega_x * t),

        amplitude_y
        * omega_y
        * np.cos(omega_y * t),

        0.0

    ])

    return (
        x_ref,
        xd_ref
    )


# ==================================================
# 3. 限制末端期望速度
# ==================================================

def clip_norm(
    vector,
    max_norm
):

    norm = np.linalg.norm(
        vector
    )

    if norm > max_norm:

        return (
            vector
            * max_norm
            / norm
        )

    return vector


# ==================================================
# 4. 绘制实验结果
# ==================================================

def plot_results(log):

    t = np.asarray(
        log["time"]
    )

    actual = np.asarray(
        log["position"]
    )

    desired = np.asarray(
        log["desired_position"]
    )

    singularity = np.asarray(
        log["sigma_min"]
    )

    solve_time = np.asarray(
        log["solve_time"]
    )

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(11, 12),
        sharex=True
    )

    # 末端位置跟踪
    for i, name in enumerate(
        ["X", "Y", "Z"]
    ):

        axes[0].plot(
            t,
            actual[:, i],
            label=f"Actual {name}"
        )

        axes[0].plot(
            t,
            desired[:, i],
            "--",
            label=f"Desired {name}"
        )

    axes[0].set_ylabel(
        "Position (m)"
    )

    axes[0].legend()

    axes[0].grid(True)

    # 位置误差
    error = np.linalg.norm(
        actual - desired,
        axis=1
    )

    axes[1].plot(
        t,
        error
    )

    axes[1].set_ylabel(
        "Position Error (m)"
    )

    axes[1].grid(True)

    # 最小奇异值
    axes[2].plot(
        t,
        singularity
    )

    axes[2].set_ylabel(
        "Minimum Singular Value"
    )

    axes[2].grid(True)

    # QP 求解时间
    axes[3].plot(
        t,
        solve_time * 1000
    )

    axes[3].set_ylabel(
        "Solve Time (ms)"
    )

    axes[3].set_xlabel(
        "Time (s)"
    )

    axes[3].grid(True)

    plt.tight_layout()

    plt.show()


# ==================================================
# 5. 主程序
# ==================================================

def main():

    # ==============================================
    # 1. 初始化 Pinocchio
    # ==============================================

    robot = SO101PinocchioModel(
        URDF_PATH
    )

    # ==============================================
    # 2. 初始化 MuJoCo
    # ==============================================

    model = mujoco.MjModel.from_xml_path(
        str(MJCF_PATH)
    )

    data = mujoco.MjData(
        model
    )

    # 场景中位置执行器与关节同名，按机械臂关节顺序读取，排除夹爪。
    qpos_addresses = [model.joint(name).qposadr[0] for name in ARM_JOINT_NAMES]
    actuator_ids = [model.actuator(name).id for name in ARM_JOINT_NAMES]

    sim_dt = model.opt.timestep

    steps_per_control = int(
        round(CONTROL_DT / sim_dt)
    )

    if steps_per_control < 1:

        raise ValueError(
            "CONTROL_DT must not be smaller than simulation timestep"
        )

    control_dt = (
        steps_per_control * sim_dt
    )

    # ==============================================
    # 3. 获取运动限制
    # ==============================================

    q_min, q_max = robot.get_joint_limits()
    urdf_velocity_limit = robot.model.velocityLimit[robot.arm_v_indices]

    # 第一轮仿真采用保守的速度上限。
    # 这不是执行器的厂家额定参数。

    demo_velocity_limit = np.deg2rad(
        np.full(5, 20.0)
    )

    qdot_max = np.minimum(
        urdf_velocity_limit,
        demo_velocity_limit
    )

    # 第一轮仿真使用的加速度限制。
    qddot_max = np.deg2rad(
        np.full(5, 60.0)
    )

    # ==============================================
    # 4. 初始化机械臂
    # ==============================================

    q_initial = np.asarray(
        DEMO_Q_START,
        dtype=float
    ).copy()

    mujoco.mj_resetData(
        model,
        data
    )

    data.qpos[
        qpos_addresses
    ] = q_initial

    data.qvel[:] = 0.0

    mujoco.mj_forward(
        model,
        data
    )

    # ==============================================
    # 5. 获取初始末端状态
    # ==============================================

    x_initial = robot.forward_kinematics(q_initial)["position"]

    # ==============================================
    # 6. 设置笛卡尔工作空间
    # ==============================================

    workspace_range = np.array([
        0.03,
        0.03,
        0.03
    ])

    workspace_min = (
        x_initial - workspace_range
    )

    workspace_max = (
        x_initial + workspace_range
    )

    # ==============================================
    # 7. 初始化 QP
    # ==============================================

    q_reference = q_initial.copy()
    q_target = q_initial.copy()

    qdot_previous = np.zeros(5)

    # ==============================================
    # 8. 数据记录
    # ==============================================

    log = {

        "time": [],

        "position": [],

        "desired_position": [],

        "sigma_min": [],

        "solve_time": [],

        "qdot": [],

    }

    # ==============================================
    # 9. 启动仿真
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
            # 当前关节状态
            # --------------------------------------

            q = data.qpos[
                qpos_addresses
            ].copy()

            x = robot.forward_kinematics(q)["position"]
            Jv = robot.compute_position_jacobian(q)

            # --------------------------------------
            # 期望末端轨迹
            # --------------------------------------

            x_ref, xd_ref = (
                desired_cartesian_trajectory(
                    data.time,
                    x_initial
                )
            )

            # --------------------------------------
            # 构造期望末端速度
            # --------------------------------------

            Kp_cartesian = 2.0

            desired_velocity = (

                xd_ref

                + Kp_cartesian
                * (x_ref - x)

            )

            desired_velocity = clip_norm(
                desired_velocity,
                MAX_TASK_SPEED
            )

            # --------------------------------------
            # 奇异性速度调节
            # --------------------------------------

            (
                desired_velocity,
                sigma_min,
                singularity_scale
            ) = singularity_speed_scale(

                jacobian=Jv,

                desired_velocity=desired_velocity,

                sigma_stop=0.01,

                sigma_slow=0.05,

            )

            # --------------------------------------
            # QP 求解
            # --------------------------------------

            qdot_command, solution = (
                solve_velocity_qp(

                    jacobian=Jv,

                    desired_velocity=desired_velocity,

                    q=q,

                    qdot_previous=qdot_previous,

                    dt=control_dt,

                    q_min=q_min,

                    q_max=q_max,

                    qdot_max=qdot_max,

                    qddot_max=qddot_max,

                    q_reference=q_reference,

                    task_weights=np.array([
                        1.0,
                        1.0,
                        1.0
                    ]),

                    posture_gain=0.5,

                    posture_weight=1e-3,

                    smoothing_weight=1e-3,

                    joint_margin=np.deg2rad(2.0),

                    x=x,

                    workspace_min=workspace_min,

                    workspace_max=workspace_max,

                    workspace_margin=0.003,

                )
            )

            # --------------------------------------
            # 关节速度积分
            # --------------------------------------

            # 沿用阶段 7 的位置指令积分，避免每周期累积重力造成的跟踪偏差。
            q_target += qdot_command * control_dt

            q_target = np.clip(

                q_target,

                q_min + np.deg2rad(2.0),

                q_max - np.deg2rad(2.0)

            )

            # --------------------------------------
            # 更新位置执行器
            # --------------------------------------

            data.ctrl[
                actuator_ids
            ] = q_target

            qdot_previous = (
                qdot_command.copy()
            )

            # --------------------------------------
            # 仿真推进
            # --------------------------------------

            for _ in range(
                steps_per_control
            ):

                mujoco.mj_step(
                    model,
                    data
                )

                viewer.sync()

                if not viewer.is_running():

                    break

            # --------------------------------------
            # 记录数据
            # --------------------------------------

            log["time"].append(
                data.time
            )

            log["position"].append(
                x.copy()
            )

            log["desired_position"].append(
                x_ref.copy()
            )

            log["sigma_min"].append(
                sigma_min
            )

            log["solve_time"].append(
                solution.solve_time
            )

            log["qdot"].append(
                qdot_command.copy()
            )

    # ==============================================
    # 10. 绘制实验结果
    # ==============================================

    plot_results(log)

    print(
        "Average QP solve time:",
        np.mean(log["solve_time"]) * 1000,
        "ms"
    )

    print(
        "Maximum QP solve time:",
        np.max(log["solve_time"]) * 1000,
        "ms"
    )


if __name__ == "__main__":

    main()
