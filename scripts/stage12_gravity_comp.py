"""SO-101 相机版位置环重力辅助。默认只读，--run 启动手动拖动。"""

import argparse
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from config.robot_config import CAMERA_URDF_PATH
from so101.control.gravity_assist import GravityAssist
from so101.dynamics import SO101Dynamics
from so101.hardware.movej import ArmConfig, PERIOD
from so101.hardware.position_loop import (
    checked_target, describe_servos, enable_at_rest, prepare_position, snapshot,
)
from so101.hardware.sts3215 import read_counts, write_goals
from so101.model.pinocchio_model import SO101PinocchioModel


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


def run_assist(port, config, dynamics, args):
    lower, upper, q, states, expected = prepare_position(port, config, dynamics.robot)
    goal = config.decode(expected)
    controller = GravityAssist(q, goal, config.limits.velocity, args.stiffness, args.gain,
                               np.deg2rad(args.max_offset), np.deg2rad(args.deadband))
    report(dynamics, q)
    enable_at_rest(port, config, lower, upper, q, states, expected)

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
        raw = checked_target(config, lower, upper, q, controller.command)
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
