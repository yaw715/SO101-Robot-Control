"""SO-101 相机版位置环重力辅助。默认只读，--run 启动手动拖动。"""

import argparse
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from config.robot_config import ARM_JOINT_NAMES, CAMERA_URDF_PATH
from so101.control.gravity_assist import GravityAssist
from so101.dynamics import SO101Dynamics
from so101.hardware.movej import ArmConfig, MAX_LAG, PERIOD, tracking_fault
from so101.hardware.sts3215 import (
    enable_position, read_bytes, read_counts, read_identity, read_position_state, write_goals,
)
from so101.model.pinocchio_model import SO101PinocchioModel


def describe_servos(port, config):
    for name, motor_id in zip(ARM_JOINT_NAMES, config.ids, strict=True):
        model, major, minor, mode, enabled = read_identity(port, motor_id)
        print(f"{name:14} ID={motor_id} model={model} firmware={major}.{minor} "
              f"mode={mode} torque_enable={enabled}")
        if mode not in (0, 1, 2):
            raise RuntimeError(f"ID={motor_id} 模式 {mode} 无法确认绝对位置语义")


def calculate(dynamics, q):
    robot = dynamics.robot
    if not np.isfinite(q).all() or np.any((q < robot.lower_limits) | (q > robot.upper_limits)):
        raise ValueError("关节角无效或超出模型范围")
    tau = dynamics.gravity_compensation_torque(q)
    if not np.isfinite(tau).all():
        raise ValueError("重力补偿力矩无效")
    return tau


def report(dynamics, q):
    tau = calculate(dynamics, q)
    angles = " ".join(f"{value:7.2f}" for value in np.rad2deg(q))
    torques = " ".join(f"{value:+.5f}" for value in tau)
    print(f"J1-J5 deg [{angles}]  g(q) N·m [{torques}]", flush=True)


def bounds(port, config, robot):
    limits = np.array([np.frombuffer(read_bytes(port, i, 9, 4), dtype="<u2") for i in config.ids])
    if np.any(limits[:, 0] >= limits[:, 1]) or np.any(limits > 4095):
        raise ValueError("需要有效的单圈舵机限位")
    low = np.maximum(config.lower, limits[:, 0])
    high = np.minimum(config.upper, limits[:, 1])
    if np.any(low >= high):
        raise ValueError("标定与舵机限位无交集")
    a, b = config.decode(low), config.decode(high)
    lower = np.maximum(robot.lower_limits, np.minimum(a, b))
    upper = np.minimum(robot.upper_limits, np.maximum(a, b))
    if np.any(lower >= upper):
        raise ValueError("模型与硬件限位无交集")
    return lower, upper


def snapshot(port, config, lower, upper, expected=None):
    states = [read_position_state(port, i) for i in config.ids]
    raw = np.array([s.position for s in states])
    q = config.decode(raw)
    if np.any((q < lower) | (q > upper)):
        raise RuntimeError("实测位置超出限位交集")
    if expected is not None:
        if not all(s.enabled for s in states):
            raise RuntimeError("扭矩使能状态变化")
        if not np.array_equal([s.goal for s in states], expected):
            raise RuntimeError("位置指令回读不一致，已停止跟随")
        sent = config.decode(expected)
        if np.any(np.abs(q - sent) > MAX_LAG):
            raise tracking_fault("位置跟踪误差超过 5°", sent, q)
    return q, states


def run_assist(port, config, dynamics, args):
    lower, upper = bounds(port, config, dynamics.robot)
    q, states = snapshot(port, config, lower, upper)
    if any(s.moving for s in states):
        raise RuntimeError("请先托稳并静止机械臂")
    # 保留已使能轴的保持指令。未使能轴先将原目标覆盖为实测位置。
    expected = np.array([s.goal if s.enabled else s.position for s in states])
    goal = config.decode(expected)
    if np.any((goal < lower) | (goal > upper) | (np.abs(goal - q) > MAX_LAG)):
        raise RuntimeError("原位置指令越界或与实测位置偏差过大")
    controller = GravityAssist(q, goal, config.limits.velocity, args.stiffness, args.gain,
                               np.deg2rad(args.max_offset), np.deg2rad(args.deadband))
    report(dynamics, q)
    off = [i for i, s in zip(config.ids, states) if not s.enabled]
    if off:
        write_goals(port, config.ids, expected)
        check, after = snapshot(port, config, lower, upper)
        if (not np.array_equal([s.goal for s in after], expected)
                or np.any(np.abs(check - q) > np.deg2rad(0.3))
                or any(s.moving for s in after)):
            raise RuntimeError("使能前目标回读失败或机械臂未静止")
        enable_position(port, off)

    print("正在平滑加载补偿，请保持静止。Ctrl+C 停止跟随，保留最后的位置指令。")
    start = last = time.perf_counter()
    next_print = controller.RAMP + controller.SETTLE
    previous = q
    while True:
        time.sleep(max(0, last + PERIOD - time.perf_counter()))
        q, _ = snapshot(port, config, lower, upper, expected)
        now = time.perf_counter()
        dt = now - last
        if args.seconds is not None and now - start >= args.seconds:
            return
        if np.any(np.abs(q - previous) > np.deg2rad(75 * dt + 0.3)):
            raise RuntimeError("实测关节速度过快，已停止跟随")
        gravity = calculate(dynamics, q)
        command = controller.step(q, gravity, dt)
        # 限制内部参考，避免饱和后仍累积越界目标。
        controller.command = np.clip(command, lower, upper)
        raw = config.encode(controller.command)
        target = config.decode(raw)
        if np.any((target < lower) | (target > upper)):
            raise RuntimeError("量化后目标越界")
        if np.any(np.abs(target - q) > MAX_LAG):
            raise tracking_fault("目标偏差超过 5°", target, q)
        if time.perf_counter() - last > 0.1:
            raise RuntimeError("控制周期超时，未发送过期指令")
        if not np.array_equal(raw, expected):
            write_goals(port, config.ids, raw)
            expected = raw
        last, previous = now, q
        if now - start >= next_print:
            axes = ",".join(f"J{i+1}" for i in np.flatnonzero(controller.dragging))
            print(f"可拖动 · 跟随轴 {axes or '无'} · 角度 {np.rad2deg(q).round(1)}", flush=True)
            next_print = now - start + 0.5


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--once", action="store_true", help="只读取一次实机反馈")
    modes.add_argument("--run", action="store_true", help="使能五轴并运行位置环拖动辅助")
    modes.add_argument("--offline-deg", type=float, nargs=5, metavar="DEG",
                       help="指定五轴角度离线计算，不打开串口")
    parser.add_argument("--gain", type=float, default=0.6, help="补偿比例 0~1，默认 0.6")
    parser.add_argument("--stiffness", type=float, nargs=5, default=[16.0] * 5,
                        help="J1~J5 等效刚度估计 (N·m/rad)，默认各 16，非寄存器值")
    parser.add_argument("--max-offset", type=float, default=2.0, help="最大补偿角 (度)")
    parser.add_argument("--deadband", type=float, default=0.8, help="开始跟随的位移 (度)")
    parser.add_argument("--seconds", type=float, help="限制实机辅助运行时长 (秒)")
    args = parser.parse_args(argv)
    if args.seconds is not None and (not args.run or not np.isfinite(args.seconds) or args.seconds <= 0):
        parser.error("--seconds 需要配合 --run 并指定正数")
    dynamics = SO101Dynamics(SO101PinocchioModel(CAMERA_URDF_PATH))
    print(f"{CAMERA_URDF_PATH.name} · 支架 20 g + 相机 15 g · 夹爪按 0 rad 计算")
    if not args.run:
        print("仅计算理论重力矩，不向舵机输出力矩。")
    if args.offline_deg is not None:
        report(dynamics, np.deg2rad(args.offline_deg))
        return

    config = ArmConfig.load(ROOT / "config/local/movej.json")
    print(config.port, "· 实机位置环辅助" if args.run else "· 只读，Ctrl+C 退出")
    import serial
    with serial.Serial(config.port, baudrate=1_000_000, timeout=0.1, write_timeout=0.1) as port:
        port.reset_input_buffer()
        describe_servos(port, config)
        if args.run:
            return run_assist(port, config, dynamics, args)
        while True:
            q = config.decode(np.array([read_counts(port, i) for i in config.ids]))
            report(dynamics, q)
            if args.once:
                return
            time.sleep(0.1)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n已停止，未关闭舵机扭矩。")
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        sys.exit(f"重力辅助中止 · {exc}")
