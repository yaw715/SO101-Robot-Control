"""SO-101 位置环近似 XYZ 或关节阻抗。默认只读，--run 才会使能和写入位置。"""

import argparse
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from config.robot_config import CAMERA_URDF_PATH
from so101.control.arm_impedance import ArmImpedance
from so101.dynamics import SO101Dynamics
from so101.hardware.movej import ArmConfig, PERIOD
from so101.hardware.position_loop import (
    checked_target, describe_servos, enable_at_rest, prepare_position, snapshot,
)
from so101.hardware.sts3215 import speed_unit_deg_s, write_goals
from so101.model.pinocchio_model import SO101PinocchioModel


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--run", action="store_true", help="使能五轴并执行回弹控制")
    parser.add_argument("--seconds", type=float, help="调零后运行秒数，默认直到 Ctrl+C")
    parser.add_argument("--profile", choices=["xyz", "joint"], default="xyz", help="末端阻抗或五轴关节阻抗")
    parser.add_argument("--stiffness", type=float, nargs=3, help="仅 xyz 刚度 (N/m)，默认 40 40 50")
    parser.add_argument("--damping", type=float, nargs=3, help="仅 xyz 阻尼 (N·s/m)，默认 8 8 10")
    parser.add_argument("--servo-stiffness", type=float, nargs=5, default=[16]*5,
                        help="J1~J5 位置环等效刚度 (N·m/rad)，不写 PID")
    args = parser.parse_args(argv)
    if args.profile == "joint" and (args.stiffness is not None or args.damping is not None):
        parser.error("--stiffness 和 --damping 仅适用于 xyz 模式")
    args.stiffness = args.stiffness or [40, 40, 50]
    args.damping = args.damping or [8, 8, 10]
    if args.seconds is not None and (not np.isfinite(args.seconds) or args.seconds <= 0):
        parser.error("--seconds 必须为有限正数")
    return args


def run(port, config, dynamics, args):
    lower, upper, q, states, expected = prepare_position(port, config, dynamics.robot)
    if not args.run and not all(s.enabled for s in states):
        raise RuntimeError("只读预览需要五轴已使能并保持静止，未更改使能状态")
    sent = config.decode(expected)
    controller = ArmImpedance(dynamics, q, sent, config.limits,
                              args.stiffness, args.damping, args.servo_stiffness, profile=args.profile)
    scale = config.signs * np.deg2rad([speed_unit_deg_s(port, i) for i in config.ids])
    if args.run:
        enable_at_rest(port, config, lower, upper, q, states, expected)
    print("请保持静止，正在记录初始平衡点。")
    samples = []
    for i in range(40):
        time.sleep(PERIOD)
        q, states = snapshot(port, config, lower, upper, expected)
        if i >= 15:
            if any(s.moving for s in states):
                raise RuntimeError("调零时舵机仍在运动")
            samples.append(q)
    if np.any(np.ptp(samples, axis=0) > np.deg2rad(0.3)):
        raise RuntimeError("调零时关节波动超过 0.3°")
    controller.reset(np.median(samples, axis=0), sent)
    print("实机阻抗已启动，松手将回弹。" if args.run else "只读预览，不发送位置目标。")
    print("初始 XYZ (mm)", (controller.x0 * 1000).round(1), args.profile,
          "五轴关节弹簧，末端修正上限 0.2 N" if controller.joint else "XYZ 虚拟力上限 3 N",
          "均非实测接触力")
    start = last = next_print = time.perf_counter()
    previous = q
    while True:
        time.sleep(max(0, last + 0.01 - time.perf_counter()))
        q, states = snapshot(port, config, lower, upper, expected)
        now = time.perf_counter()
        dt = now - last
        if args.seconds is not None and now - start >= args.seconds:
            break
        if np.any(np.abs(q - previous) > np.deg2rad(75 * dt + 0.3)):
            raise RuntimeError("关节移动过快")
        measured = scale * np.array([s.speed_raw for s in states])
        command = controller.step(q, dt, measured)
        if args.run:
            raw = checked_target(config, lower, upper, q, command)
            if time.perf_counter() - last > 0.1:
                raise RuntimeError("控制周期超时，未发送过期指令")
            if not np.array_equal(raw, expected):
                write_goals(port, config.ids, raw)
                expected = raw
        if now >= next_print:
            feedback = (f"关节虚拟力矩(N·m) {controller.joint_torque.round(3)}  "
                        f"末端修正(N) {controller.joint.trim.round(3)}" if controller.joint
                        else f"虚拟恢复力(N) {controller.force.round(2)}")
            print(f"{now-start:6.2f}s  XYZ 偏移(mm) {(controller.displacement * 1000).round(1)}  "
                  f"{feedback}", flush=True)
            next_print = now + 0.25
        previous, last = q, now


def main(argv=None):
    args = arguments(argv)
    config = ArmConfig.load(ROOT / "config/local/movej.json")
    dynamics = SO101Dynamics(SO101PinocchioModel(CAMERA_URDF_PATH))
    print(config.port, CAMERA_URDF_PATH.name, "实机阻抗" if args.run else "只读预览")
    import serial
    with serial.Serial(config.port, baudrate=1_000_000, timeout=0.1, write_timeout=0.1) as port:
        port.reset_input_buffer()
        describe_servos(port, config)
        run(port, config, dynamics, args)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n已停止发送，未关闭舵机扭矩。")
    except (OSError, RuntimeError, ValueError, KeyError, np.linalg.LinAlgError) as exc:
        sys.exit(f"阻抗中止 · {exc}")
