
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
# 2. 导入项目模块
# ==================================================

from config.robot_config import (
    URDF_PATH,
    MJCF_PATH,
    ARM_JOINT_NAMES,
)

from config.motion_limits import (
    DEMO_Q_START,
    DEMO_Q_GOAL,
    DEMO_VELOCITY_LIMITS,
    DEMO_ACCELERATION_LIMITS,
    DEMO_JERK_LIMITS,
    DEMO_DT,
)

from so101.model.pinocchio_model import (
    SO101PinocchioModel
)

from so101.motion import (
    SO101MotionPlanner
)


# ==================================================
# 3. 获取 MuJoCo 关节地址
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
# 4. 获取位置执行器 ID
# ==================================================

def get_position_actuators(model):

    actuator_ids = []

    for joint_name in ARM_JOINT_NAMES:

        matched_ids = []

        for actuator_id in range(model.nu):

            if (
                model.actuator_trntype[actuator_id]
                != mujoco.mjtTrn.mjTRN_JOINT
            ):

                continue

            joint_id = int(
                model.actuator_trnid[actuator_id, 0]
            )

            name = mujoco.mj_id2name(
                model,
                mujoco.mjtObj.mjOBJ_JOINT,
                joint_id
            )

            if name == joint_name:

                matched_ids.append(
                    actuator_id
                )

        if len(matched_ids) != 1:

            raise RuntimeError(
                f"Joint {joint_name} must have exactly "
                f"one actuator. Found: {len(matched_ids)}"
            )

        actuator_id = matched_ids[0]

        # Position actuator 的 biasprm[1] = -kp
        # 通过这个特征排除普通 motor actuator。
        kp = model.actuator_gainprm[
            actuator_id, 0
        ]

        bias_kp = model.actuator_biasprm[
            actuator_id, 1
        ]

        if (
            kp <= 0
            or not np.isclose(
                bias_kp,
                -kp,
                rtol=1e-5,
                atol=1e-8
            )
        ):

            raise RuntimeError(
                f"Actuator for {joint_name} "
                "does not look like a position actuator."
            )

        # 本阶段先使用最简单的单位传动比。
        gear = model.actuator_gear[
            actuator_id, 0
        ]

        if not np.isclose(gear, 1.0):

            raise RuntimeError(
                f"{joint_name}: expected gear=1, "
                f"but got {gear}. "
                "Handle actuator transmission scaling first."
            )

        actuator_ids.append(
            actuator_id
        )

        kv = -model.actuator_biasprm[
            actuator_id, 2
        ]

        print(
            f"{joint_name}: actuator={actuator_id}, "
            f"kp={kp:.3f}, kv={kv:.3f}"
        )

    return np.asarray(
        actuator_ids,
        dtype=int
    )


# ==================================================
# 5. 轨迹插值
# ==================================================

def get_desired_position(
    trajectory,
    current_time
):

    return np.array([

        np.interp(
            current_time,
            trajectory.t,
            trajectory.q[:, i]
        )

        for i in range(len(ARM_JOINT_NAMES))

    ])


# ==================================================
# 6. 绘制跟踪结果
# ==================================================

def plot_tracking_results(
    time_values,
    q_desired,
    q_actual
):

    errors = (
        q_desired - q_actual
    )

    rmse = np.sqrt(
        np.mean(errors**2, axis=0)
    )

    max_error = np.max(
        np.abs(errors),
        axis=0
    )

    print("\n========== Tracking Metrics ==========")

    for i, name in enumerate(ARM_JOINT_NAMES):

        print(
            f"{name}: "
            f"RMSE={np.rad2deg(rmse[i]):.4f} deg, "
            f"Max={np.rad2deg(max_error[i]):.4f} deg"
        )

    print("======================================")

    # ==========================================
    # 关节位置跟踪
    # ==========================================

    fig, axes = plt.subplots(
        5,
        1,
        figsize=(12, 13),
        sharex=True
    )

    for i, ax in enumerate(axes):

        ax.plot(
            time_values,
            np.rad2deg(q_desired[:, i]),
            "--",
            label="Desired"
        )

        ax.plot(
            time_values,
            np.rad2deg(q_actual[:, i]),
            label="Actual"
        )

        ax.set_ylabel(
            f"Joint {i + 1} (deg)"
        )

        ax.grid(True)

        ax.legend()

    axes[-1].set_xlabel("Time (s)")

    fig.suptitle(
        "SO101 Joint Position Tracking"
    )

    plt.tight_layout()

    # ==========================================
    # 跟踪误差
    # ==========================================

    plt.figure(figsize=(12, 5))

    for i, name in enumerate(ARM_JOINT_NAMES):

        plt.plot(
            time_values,
            np.rad2deg(errors[:, i]),
            label=name
        )

    plt.xlabel("Time (s)")

    plt.ylabel("Tracking Error (deg)")

    plt.title("Joint Tracking Error")

    plt.grid(True)

    plt.legend()

    plt.tight_layout()

    plt.show()


# ==================================================
# 7. 主程序
# ==================================================

def main():

    # ==========================================
    # 1. 生成 MoveJ 轨迹
    # ==========================================

    robot = SO101PinocchioModel(
        URDF_PATH
    )

    planner = SO101MotionPlanner(
        robot
    )

    trajectory = planner.movej(

        q_start=DEMO_Q_START,

        q_goal=DEMO_Q_GOAL,

        method="s_curve",

        dt=DEMO_DT,

        velocity_limits=DEMO_VELOCITY_LIMITS,

        acceleration_limits=DEMO_ACCELERATION_LIMITS,

        jerk_limits=DEMO_JERK_LIMITS,

    )

    print("Trajectory duration:", trajectory.duration)

    # ==========================================
    # 2. 加载 MuJoCo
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

    actuator_ids = get_position_actuators(
        model
    )

    # 检查控制范围
    for i, actuator_id in enumerate(actuator_ids):

        if model.actuator_ctrllimited[actuator_id]:

            ctrl_min, ctrl_max = (
                model.actuator_ctrlrange[actuator_id]
            )

            q_min = np.min(
                trajectory.q[:, i]
            )

            q_max = np.max(
                trajectory.q[:, i]
            )

            if (
                q_min < ctrl_min - 1e-8
                or q_max > ctrl_max + 1e-8
            ):

                raise ValueError(
                    f"Trajectory exceeds actuator control "
                    f"range for {ARM_JOINT_NAMES[i]}"
                )

    # ==========================================
    # 3. 初始化仿真
    # ==========================================

    mujoco.mj_resetData(
        model,
        data
    )

    data.qpos[qpos_addresses] = (
        trajectory.q[0]
    )

    data.qvel[dof_addresses] = 0.0

    data.ctrl[actuator_ids] = (
        trajectory.q[0]
    )

    mujoco.mj_forward(
        model,
        data
    )

    # ==========================================
    # 4. 日志
    # ==========================================

    time_log = []

    q_desired_log = []

    q_actual_log = []

    # 轨迹完成后继续保持目标位置
    hold_time = 1.0

    total_duration = (
        trajectory.duration + hold_time
    )

    # ==========================================
    # 5. 启动仿真
    # ==========================================

    print("\nLaunching MuJoCo position tracking...")

    with mujoco.viewer.launch_passive(
        model,
        data
    ) as viewer:

        while (
            viewer.is_running()
            and data.time < total_duration
        ):

            step_start = time.perf_counter()

            with viewer.lock():

                # 当前仿真时间
                current_time = data.time

                # 获取期望关节位置
                q_desired = get_desired_position(
                    trajectory,
                    current_time
                )

                # 发送给五个位置执行器
                data.ctrl[actuator_ids] = q_desired

                # 执行动力学仿真
                mujoco.mj_step(
                    model,
                    data
                )

                # 读取实际关节位置
                q_actual = (
                    data.qpos[qpos_addresses].copy()
                )

                time_log.append(
                    data.time
                )

                q_desired_log.append(
                    q_desired.copy()
                )

                q_actual_log.append(
                    q_actual
                )

            # 更新 Viewer
            viewer.sync()

            # 尽量按照真实时间运行
            elapsed = (
                time.perf_counter() - step_start
            )

            remaining = (
                model.opt.timestep - elapsed
            )

            if remaining > 0:

                time.sleep(remaining)

    # ==========================================
    # 6. 整理日志
    # ==========================================

    if len(time_log) == 0:

        raise RuntimeError(
            "No simulation data was recorded."
        )

    time_log = np.asarray(
        time_log
    )

    q_desired_log = np.asarray(
        q_desired_log
    )

    q_actual_log = np.asarray(
        q_actual_log
    )

    # ==========================================
    # 7. 绘图分析
    # ==========================================

    plot_tracking_results(

        time_values=time_log,

        q_desired=q_desired_log,

        q_actual=q_actual_log,

    )


if __name__ == "__main__":
    main()
