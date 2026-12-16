"""SO-101 五关节速度级线性 MPC 轨迹跟踪仿真。"""

import argparse
import csv
import json
from pathlib import Path
import sys
import time

import mujoco
import mujoco.viewer
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT_ROOT / "src"), str(PROJECT_ROOT)]

from config.robot_config import ARM_JOINT_NAMES, SO101_MODEL_DIR
from config.motion_limits import (
    DEMO_Q_START, DEMO_Q_GOAL, DEMO_VELOCITY_LIMITS, DEMO_ACCELERATION_LIMITS,
)
from so101.model.pinocchio_model import SO101PinocchioModel
from so101.control.mpc.linear_velocity_mpc import LinearVelocityMPC
from so101.control.mpc.reference import make_mpc_reference, quintic_joint_reference


# 1. 实验配置
URDF_PATH = SO101_MODEL_DIR / "so101_new_calib_camera.urdf"
MJCF_PATH = SO101_MODEL_DIR / "scene_admittance.xml"


# 2. 模型检查、日志和绘图
def list_model_names(model):
    print("\\n========== joints ==========")
    for jid in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
        print(
            f"joint_id={jid:2d} name={name!r} "
            f"type={int(model.jnt_type[jid])} "
            f"qposadr={int(model.jnt_qposadr[jid])} "
            f"dofadr={int(model.jnt_dofadr[jid])} "
            f"limited={bool(model.jnt_limited[jid])} "
            f"range={model.jnt_range[jid].tolist()}"
        )

    print("\\n========== actuators ==========")
    for aid in range(model.nu):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aid)
        jid = int(model.actuator_trnid[aid, 0])
        joint_name = None
        if jid >= 0 and int(model.actuator_trntype[aid]) == int(mujoco.mjtTrn.mjTRN_JOINT):
            joint_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
        print(
            f"actuator_id={aid:2d} name={name!r} joint={joint_name!r} "
            f"gear0={float(model.actuator_gear[aid, 0]):.4g} "
            f"gain_type={int(model.actuator_gaintype[aid])} "
            f"bias_type={int(model.actuator_biastype[aid])}"
        )


def save_results(records, output_dir, joint_names, make_plots=True):
    output_dir.mkdir(parents=True, exist_ok=True)
    if not records:
        print("没有有效控制记录，未生成 CSV/曲线。")
        return

    csv_path = output_dir / "linear_mpc_log.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    actual = np.array([[r[f"q_actual_{i}"] for i in range(5)] for r in records])
    ref = np.array([[r[f"q_ref_{i}"] for i in range(5)] for r in records])
    error = actual - ref
    rmse = np.sqrt(np.mean(error**2, axis=0))
    solve_ms = np.array([r["osqp_solve_ms"] for r in records])
    wall_ms = np.array([r["mpc_wall_ms"] for r in records])
    violation = np.array([r["constraint_violation"] for r in records])

    metrics = {
        "joint_names": joint_names,
        "rmse_rad": {n: float(v) for n, v in zip(joint_names, rmse)},
        "max_abs_error_rad": {
            n: float(v) for n, v in zip(joint_names, np.max(np.abs(error), axis=0))
        },
        "osqp_solve_ms_mean": float(np.mean(solve_ms)),
        "osqp_solve_ms_max": float(np.max(solve_ms)),
        "mpc_wall_ms_mean": float(np.mean(wall_ms)),
        "mpc_wall_ms_max": float(np.max(wall_ms)),
        "max_constraint_violation": float(np.max(violation)),
        "sample_count": len(records),
    }
    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\\n========== 实验结果 ==========")
    for name, value in zip(joint_names, rmse):
        print(f"{name:20s} RMSE = {value:.6f} rad")
    print(f"OSQP 求解时间：mean={np.mean(solve_ms):.3f} ms, max={np.max(solve_ms):.3f} ms")
    print(f"MPC 墙钟耗时：mean={np.mean(wall_ms):.3f} ms, max={np.max(wall_ms):.3f} ms")
    print(f"最大约束违反量：{np.max(violation):.3e}")
    print(f"CSV：{csv_path}")
    print(f"指标：{metrics_path}")

    if make_plots:
        try:
            import matplotlib.pyplot as plt
            t = np.array([r["sim_time"] for r in records])

            plt.figure(figsize=(13, 7))
            for i, name in enumerate(joint_names):
                plt.plot(t, actual[:, i], label=f"{name} actual")
                plt.plot(t, ref[:, i], "--", label=f"{name} reference")
            plt.xlabel("Simulation time (s)")
            plt.ylabel("Joint position (rad)")
            plt.title("SO101 Linear MPC - Joint Tracking")
            plt.grid(True)
            plt.legend(ncol=2)
            plt.tight_layout()
            plt.savefig(output_dir / "joint_tracking.png", dpi=160)
            plt.close()

            plt.figure(figsize=(11, 5))
            plt.plot(t, solve_ms, label="OSQP solve time")
            plt.plot(t, wall_ms, label="MPC wall time")
            plt.xlabel("Simulation time (s)")
            plt.ylabel("Time (ms)")
            plt.title("MPC Computation Time")
            plt.grid(True)
            plt.legend()
            plt.tight_layout()
            plt.savefig(output_dir / "computation_time.png", dpi=160)
            plt.close()
            print(f"曲线目录：{output_dir}")
        except ImportError:
            print("未安装 matplotlib，跳过绘图。")


# ----------------------------------------------------------------------
# 3. 命令行参数
# ----------------------------------------------------------------------

def parse_vec(text, name):
    vals = [float(x.strip()) for x in text.split(",") if x.strip()]
    if len(vals) == 1:
        return np.full(5, vals[0])
    if len(vals) != 5:
        raise ValueError(f"{name} 需要一个标量或 5 个逗号分隔的数值。")
    return np.asarray(vals, dtype=float)



def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--xml", default=MJCF_PATH, help="MuJoCo XML 路径")
    parser.add_argument("--list-names", action="store_true", help="列出 XML 的 joint/actuator 名称")
    parser.add_argument("--joint-names", default=None, help="5 个运动关节名，逗号分隔，不含夹爪")
    parser.add_argument("--actuator-names", default=None, help="5 个 position actuator 名称；默认与 joint 同名")
    parser.add_argument("--q-start", default=None, help="初始关节角，5 个值，rad")
    parser.add_argument("--q-goal", default=None, help="目标关节角，5 个值，rad")
    parser.add_argument("--q-min", default=None, help="可选关节下限，5 个值，rad")
    parser.add_argument("--q-max", default=None, help="可选关节上限，5 个值，rad")
    parser.add_argument("--qdot-max", default=None, help="速度上限，rad/s")
    parser.add_argument("--qddot-max", default=None, help="加速度上限，rad/s^2")
    parser.add_argument("--joint-margin", type=float, default=0.03)
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--control-substeps", type=int, default=10)
    parser.add_argument("--duration", type=float, default=4.0)
    parser.add_argument("--settle-time", type=float, default=1.0)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--output-dir", default="data/stage10/linear_mpc")
    return parser.parse_args()



def main():
    args = parse_args()
    model = mujoco.MjModel.from_xml_path(str(Path(args.xml).expanduser().resolve()))
    if args.list_names:
        list_model_names(model)
        return

    # 1. 按关节名映射位置、速度和位置执行器，排除夹爪。
    joint_names = ARM_JOINT_NAMES
    if args.joint_names:
        joint_names = [name.strip() for name in args.joint_names.split(",")]
    actuator_names = joint_names
    if args.actuator_names:
        actuator_names = [name.strip() for name in args.actuator_names.split(",")]
    if len(set(joint_names)) != 5 or len(joint_names) != 5 or len(actuator_names) != 5:
        raise ValueError("需要五个不同的关节和五个对应的位置执行器")

    joints = np.array([model.joint(name).id for name in joint_names])
    actuators = np.array([model.actuator(name).id for name in actuator_names])
    if np.any(model.jnt_type[joints] != mujoco.mjtJoint.mjJNT_HINGE):
        raise ValueError("机械臂关节必须是单自由度旋转关节")
    qpos_addresses = model.jnt_qposadr[joints]
    dof_addresses = model.jnt_dofadr[joints]
    gears = model.actuator_gear[actuators, 0]
    if (np.any(model.actuator_trntype[actuators] != mujoco.mjtTrn.mjTRN_JOINT)
            or np.any(model.actuator_trnid[actuators, 0] != joints)
            or np.any(model.actuator_gaintype[actuators] != mujoco.mjtGain.mjGAIN_FIXED)
            or np.any(model.actuator_biastype[actuators] != mujoco.mjtBias.mjBIAS_AFFINE)
            or np.any(model.actuator_gainprm[actuators, 0] <= 0)
            or np.any(model.actuator_biasprm[actuators, 1] >= 0)
            or np.any(np.abs(gears) < 1e-10)
            or np.any(np.abs(model.actuator_gear[actuators, 1:]) > 1e-10)):
        raise ValueError("请检查关节与位置执行器的对应关系和传动参数")

    # 2. 默认场景复用项目 URDF 和演示配置，自定义模型沿用 XML 限位。
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    if Path(args.xml).resolve() == MJCF_PATH.resolve() and joint_names == ARM_JOINT_NAMES:
        robot = SO101PinocchioModel(URDF_PATH)
        q_min, q_max = robot.get_joint_limits()
        q_start = DEMO_Q_START.copy()
        q_goal = DEMO_Q_GOAL.copy()
        qdot_max = np.minimum(DEMO_VELOCITY_LIMITS, robot.model.velocityLimit[robot.arm_v_indices])
        qddot_max = DEMO_ACCELERATION_LIMITS
    else:
        if not args.q_min and not np.all(model.jnt_limited[joints]):
            raise ValueError("自定义模型缺少关节限位，请指定 --q-min 和 --q-max")
        q_min, q_max = model.jnt_range[joints].T
        q_start = data.qpos[qpos_addresses].copy()
        q_goal = None
        qdot_max = np.ones(5)
        qddot_max = np.full(5, 2.0)

    if (args.q_min is None) != (args.q_max is None):
        raise ValueError("--q-min 和 --q-max 必须同时提供")
    if args.q_min:
        q_min = parse_vec(args.q_min, "q_min")
        q_max = parse_vec(args.q_max, "q_max")
    if args.qdot_max:
        qdot_max = parse_vec(args.qdot_max, "qdot_max")
    if args.qddot_max:
        qddot_max = parse_vec(args.qddot_max, "qddot_max")
    if args.joint_margin < 0:
        raise ValueError("joint-margin 不能为负数")
    margin = args.joint_margin
    safe_min = q_min + margin
    safe_max = q_max - margin
    if args.q_start:
        q_start = parse_vec(args.q_start, "q_start")
    if args.q_goal:
        q_goal = parse_vec(args.q_goal, "q_goal")
    elif q_goal is None:
        q_goal = np.clip(q_start + [0.25, -0.20, 0.15, -0.10, 0.10], safe_min, safe_max)
    for q in (q_start, q_goal):
        if not np.all((safe_min <= q) & (q <= safe_max)):
            raise ValueError("起点或目标超出关节安全边界")
    if np.allclose(q_start, q_goal):
        raise ValueError("起点和目标位置相同")

    # 3. 初始化控制器
    if args.control_substeps < 1 or args.horizon < 1:
        raise ValueError("control-substeps 和 horizon 必须为正整数。")
    if args.duration <= 0 or args.settle_time < 0:
        raise ValueError("duration 必须 > 0，settle-time 必须 >= 0。")

    dt = float(model.opt.timestep) * args.control_substeps

    # 第一轮可用权重；后续通过 Q/R/S 对比实验进行调整。
    Q = np.diag([100.0, 100.0, 80.0, 50.0, 30.0])
    R = 0.05 * np.eye(5)
    S = 0.20 * np.eye(5)

    mpc = LinearVelocityMPC(
        horizon=args.horizon,
        dt=dt,
        q_min=q_min,
        q_max=q_max,
        qdot_max=qdot_max,
        qddot_max=qddot_max,
        Q=Q,
        R=R,
        S=S,
        Qf=2.0 * Q,
        joint_margin=margin,
    )

    print("\\n========== SO101 Linear MPC ==========")
    print("Joint order:", joint_names)
    print("Actuator order:", actuator_names)
    print("q_start (rad):", np.round(q_start, 4))
    print("q_goal  (rad):", np.round(q_goal, 4))
    print(f"MuJoCo timestep = {model.opt.timestep:.6f} s")
    print(f"MPC dt = {dt:.6f} s, N = {args.horizon}, prediction time = {dt * args.horizon:.3f} s")


    data.qpos[qpos_addresses] = q_start
    q_target = q_start.copy()
    qdot_previous = np.zeros(5)
    ctrl_min, ctrl_max = model.actuator_ctrlrange[actuators].T
    limited = model.actuator_ctrllimited[actuators].astype(bool)
    data.ctrl[actuators] = gears * q_target
    mujoco.mj_forward(model, data)

    # 4. 滚动优化，每周期只执行第一步速度指令。
    viewer = None if args.headless else mujoco.viewer.launch_passive(model, data)
    records = []
    start_time = time.perf_counter()
    try:
        for count in range(1, int(np.ceil((args.duration + args.settle_time) / dt)) + 1):
            if viewer is not None and not viewer.is_running():
                break
            q = data.qpos[qpos_addresses].copy()
            qref_h, qdotref_h = make_mpc_reference(
                data.time, q_start, q_goal, args.duration, dt, args.horizon
            )
            result = mpc.solve(
                q_current=q,
                q_ref_horizon=qref_h,
                qdot_ref_horizon=qdotref_h,
                qdot_previous=qdot_previous,
            )
            qdot_previous = result.qdot_command
            # 与阶段 9 一致，用实测位置反馈，在上一位置指令上积分。
            q_target = np.clip(q_target + dt * result.qdot_command, safe_min, safe_max)
            ctrl = gears * q_target
            if np.any(limited & ((ctrl < ctrl_min - 1e-6) | (ctrl > ctrl_max + 1e-6))):
                raise ValueError("目标位置超出执行器控制范围")
            data.ctrl[actuators] = ctrl
            mujoco.mj_step(model, data, nstep=args.control_substeps)
            q_actual = data.qpos[qpos_addresses]
            qdot_actual = data.qvel[dof_addresses]
            sim_time = data.time
            q_ref_now, _ = quintic_joint_reference(
                sim_time, q_start, q_goal, args.duration
            )

            row = {
                "sim_time": sim_time,
                "osqp_solve_ms": result.solve_time * 1000.0,
                "mpc_wall_ms": result.wall_time * 1000.0,
                "iterations": result.iterations,
                "objective": result.objective,
                "constraint_violation": result.max_constraint_violation,
                "status": result.status,
            }
            for i in range(5):
                row[f"q_actual_{i}"] = float(q_actual[i])
                row[f"q_ref_{i}"] = float(q_ref_now[i])
                row[f"qdot_actual_{i}"] = float(qdot_actual[i])
                row[f"qdot_command_{i}"] = float(result.qdot_command[i])
            records.append(row)


            if count % 25 == 0:
                err = np.linalg.norm(q_actual - q_ref_now)
                print(
                    f"t={sim_time:6.3f}s | error_norm={err:.5f} rad | "
                    f"solve={result.solve_time*1000:.2f} ms | "
                    f"iter={result.iterations}"
                )

            if viewer is not None:
                viewer.sync()
                remaining = start_time + sim_time - time.perf_counter()
                if remaining > 0:
                    time.sleep(remaining)
    finally:
        if viewer is not None:
            viewer.close()

    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = Path(__file__).resolve().parents[1] / output_dir

    save_results(records, output_dir, joint_names, make_plots=not args.no_plot)


if __name__ == "__main__":
    main()
