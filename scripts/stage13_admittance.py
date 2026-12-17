"""SO-101 位置与速度融合导纳。默认只读估力，--run 才允许实机运动。"""

import argparse
from contextlib import nullcontext
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from config.robot_config import CAMERA_URDF_PATH
from so101.control.arm_admittance import (
    ArmAdmittance, DEFAULT_MASS, DEFAULT_DAMPING, DEFAULT_DEADBAND, DEFAULT_FOLLOW,
    DEFAULT_J1_FOLLOW, DEFAULT_SPEED_MM_S, MAX_SPEED_MM_S, DEFAULT_VELOCITY_GAIN,
)
from so101.dynamics import SO101Dynamics
from so101.hardware.movej import ArmConfig, MAX_LAG, PERIOD, RESOLUTION
from so101.hardware.position_loop import (
    checked_target, describe_servos, enable_at_rest, prepare_position, snapshot,
)
from so101.hardware.sts3215 import (
    SOFT_PD, speed_unit_deg_s, temporary_base_damping, temporary_soft_gains, write_goals,
)
from so101.model.pinocchio_model import SO101PinocchioModel


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--run", action="store_true", help="允许使能五轴并下发导纳位置目标")
    soft = parser.add_mutually_exclusive_group()
    soft.add_argument("--j1-damping", action="store_true",
                      help="实验：J1 仅阻尼输出，无主动保持，J2~J5 保持位置环，需 --run")
    soft.add_argument("--soft-j1", action="store_true", help="仅临时降低底座 J1 的 P/D，需 --run")
    soft.add_argument("--soft-servos", action="store_true",
                        help="临时降低位置环 P/D，退出时恢复；需要 --run 和已锁定的 EEPROM")
    parser.add_argument("--seconds", type=float, help="调零后运行秒数，默认直到 Ctrl+C")
    parser.add_argument("--mass", type=float, default=DEFAULT_MASS, help="各方向虚拟质量 (kg)")
    parser.add_argument("--damping", type=float, default=DEFAULT_DAMPING, help="各方向虚拟阻尼 (N·s/m)")
    parser.add_argument("--velocity-gain", type=float, default=DEFAULT_VELOCITY_GAIN,
                        help="同向速度辅助比例，0 关闭，最大 0.35")
    parser.add_argument("--deadband", type=float, default=DEFAULT_DEADBAND, help="仅作用于 XYZ 估力的死区 (N)")
    parser.add_argument("--follow", type=float, default=DEFAULT_FOLLOW, help="J2~J5 辅助增益 (1/s)，0 关闭全部辅助，最大 20")
    parser.add_argument("--j1-follow", type=float, default=DEFAULT_J1_FOLLOW,
                        help="底座小偏转辅助增益 (1/s)，0~45，超过 20 时 J1 死区缩小到 0.09°")
    parser.add_argument("--speed-mm-s", type=float, default=DEFAULT_SPEED_MM_S,
                        help=f"参考末端速度上限 (mm/s)，最大 {MAX_SPEED_MM_S}")
    parser.add_argument("--stiffness", nargs=5, type=float, default=[16.0]*5,
                        help="J1~J5 位置环等效刚度估计 (N·m/rad)，不是虚拟弹簧刚度")
    args = parser.parse_args(argv)
    if not 0 < args.speed_mm_s <= MAX_SPEED_MM_S:
        parser.error(f"--speed-mm-s 须在 (0, {MAX_SPEED_MM_S}]")
    if not 0 <= args.velocity_gain <= 0.35:
        parser.error("--velocity-gain 须在 0~0.35")
    if (args.soft_servos or args.soft_j1 or args.j1_damping) and not args.run:
        parser.error("柔顺档和 J1 阻尼实验必须配合 --run")
    if args.seconds is not None and (not np.isfinite(args.seconds) or args.seconds <= 0):
        parser.error("--seconds 须为有限正数")
    return args


def run(port, config, dynamics, args):
    lower, upper, q, states, expected = prepare_position(port, config, dynamics.robot)
    speed_scale = config.signs * np.deg2rad([speed_unit_deg_s(port, i) for i in config.ids])
    sent = config.decode(expected)
    stiffness = np.array(args.stiffness, dtype=float)
    gains = SOFT_PD[:1] if args.soft_j1 else (SOFT_PD if args.soft_servos else ())
    if gains:
        # P 与等效刚度近似成比例，实测静差仍在改完增益后重新调零。
        ratios = np.ones(5)
        ratios[:len(gains)] = [p / 16 for p, _ in gains]
        if np.any(np.abs(sent - q) / ratios > MAX_LAG):
            raise RuntimeError("降低刚度后预计保持偏差过大，请先减轻负载或调整姿态")
        stiffness *= ratios
    controller = ArmAdmittance(dynamics, q, sent, config.limits, stiffness,
                               args.mass, args.damping, args.deadband,
                               follow=args.follow, speed=args.speed_mm_s / 1000, j1_follow=args.j1_follow,
                               velocity_gain=args.velocity_gain, j1_damping=args.j1_damping)
    if not args.run and not all(s.enabled for s in states):
        raise RuntimeError("只读估力需要五轴已在位置模式下使能。程序没有改变使能状态。")

    with temporary_soft_gains(port, config.ids, j1_only=args.soft_j1) if gains else nullcontext():
        if gains:
            print(f"临时柔顺档 P/D {gains}，请保持静止。")
        if args.run:
            enable_at_rest(port, config, lower, upper, q, states, expected)
        control_loop(port, config, controller, args, lower, upper, expected, speed_scale)


def control_loop(port, config, controller, args, lower, upper, expected, speed_scale):
    sent = config.decode(expected)
    print("静止调零中，请勿对末端施力。")
    samples = []
    for i in range(40):
        time.sleep(PERIOD)
        q, states = snapshot(port, config, lower, upper, expected)
        if i >= 15:
            if any(s.moving for s in states):
                raise RuntimeError("调零时舵机仍在运动，请静止后重试")
            samples.append(q)
    if np.any(np.ptp(samples, axis=0) > np.deg2rad(0.3)):
        raise RuntimeError("调零时关节波动超过 0.3°，请静止后重试")
    controller.reset(np.median(samples, axis=0), sent)
    print("各轴限速 (°/s)", np.rad2deg(controller.speed_limit).round(2),
          "各轴加速度上限 (°/s^2)", np.rad2deg(controller.acceleration).round(2))
    noise = max(np.linalg.norm(controller.estimate_force(sample, sent)) for sample in samples)
    print(f"调零噪声峰值 {noise:.3f} N · XYZ 死区 {args.deadband:g} N · "
          f"关节辅助 J1 {controller.follow[0]:g}/s、J2~J5 {args.follow:g}/s · "
          f"参考限速 {args.speed_mm_s:g} mm/s · 无固定半径限制")
    if args.run and (noise >= args.deadband or
                     np.any((controller.follow > 0) & (np.abs(samples - controller.q0) > controller.deadbands))):
        raise RuntimeError("静止噪声超过响应阈值，请检查是否受力，静止后重新调零")
    mode = nullcontext()
    if args.j1_damping:
        edges = np.array([lower[0], upper[0]]) - config.reference_q[0]
        counts = config.reference_counts[0] + edges * config.signs[0] * RESOLUTION / (2 * np.pi)
        mode = temporary_base_damping(port, config.ids[0], int(np.ceil(min(counts) - 1e-8)),
                                      int(np.floor(max(counts) + 1e-8)))
    with mode:
        follow_loop(port, config, controller, args, lower, upper, expected, speed_scale, q)


def follow_loop(port, config, controller, args, lower, upper, expected, speed_scale, q):
    model = controller.admittance
    sent = config.decode(expected)
    active = slice(1, None) if args.j1_damping else slice(None)
    print("导纳已启动，可轻推末端。" if args.run else "只读估力，不下发运动指令。")
    print(f"速度辅助 {args.velocity_gain:g} · 速度单位 (°/s) {np.abs(np.rad2deg(speed_scale))}")
    print("基座坐标系 XYZ · 估计外力仅供观察 · Ctrl+C 退出，位置轴保留最后目标和使能")
    start = last = time.perf_counter()
    # 固定读请求的起始间隔，避免五次串口往返叠加在每周期等待时间上。
    period = 0.010
    next_read = start + period
    previous = q
    next_print = start
    limit_counts = np.zeros(3, dtype=int)
    frames = 0
    while True:
        time.sleep(max(0, next_read - time.perf_counter()))
        next_read = time.perf_counter() + period
        q, states = snapshot(port, config, lower, upper, expected, j1_damping=args.j1_damping)
        measured = speed_scale * np.array([s.speed_raw for s in states])
        now = time.perf_counter()
        dt = now - last
        if args.seconds is not None and now - start >= args.seconds:
            break
        if np.any(np.abs(q - previous) > np.deg2rad(75 * dt + 0.3)):
            raise RuntimeError("关节移动过快")
        if args.run:
            command, _ = controller.step(q, sent, dt, measured)
            limit_counts += (controller.cartesian_limited, controller.joint_limited, controller.accel_limited)
            frames += 1
            raw = checked_target(config, lower, upper, q, command)
            if time.perf_counter() - last > 0.1:
                raise RuntimeError("控制周期超时，未发送过期指令")
            if not np.array_equal(raw[active], expected[active]):
                write_goals(port, config.ids[active], raw[active])
                expected[active] = raw[active]
                sent = config.decode(expected)
        else:
            controller.observer.update(q, dt, measured)
            controller.estimate_force(q, sent)
        if now >= next_print:
            displacement = (controller.position(q) - model.x0) * 1000
            axis = int(np.argmax(np.abs(controller.deflection)))
            angle = np.rad2deg(controller.deflection[axis])
            state = "只读" if not args.run else (
                "跟随" if np.linalg.norm(controller.velocity) > 1e-5 else "保持"
            )
            if args.j1_damping:
                state = "J2~J5 " + state
            stats = ""
            if frames:
                xyz, joint, accel = limit_counts / frames
                pitch = "自然减速" if controller.pitch_settling else "抑制静差" if controller.pitch_hold else "响应"
                assist = np.rad2deg(np.max(np.abs(controller.velocity_assist)))
                stats = (f"  J2~J4 {pitch}  速度辅助峰值 {assist:.1f}°/s"
                         f"  主动参考 {controller.reference_speed * 1000:.1f} mm/s"
                         f"  限幅帧占比 末端速度 {xyz:.0%} 关节速度 {joint:.0%} 关节加速度 {accel:.0%}")
                limit_counts.fill(0)
                frames = 0
            base = "J1 被动阻尼" if args.j1_damping else f"J1 偏转 {np.rad2deg(controller.deflection[0]):+.2f}°"
            print(f"{now-start:6.2f}s {state}  原始估力(N) {controller.raw_force.round(2)}  "
                  f"{base}  观测速度(°/s) {np.rad2deg(controller.observer.velocity).round(1)}  "
                  f"最大偏转 J{axis+1} {angle:+.2f}°  实测位移(mm) {displacement.round(1)}{stats}", flush=True)
            next_print = now + 0.25
        last, previous = now, q


def main(argv=None):
    args = arguments(argv)
    config = ArmConfig.load(ROOT / "config/local/movej.json", rate_prefix="admittance_")
    dynamics = SO101Dynamics(SO101PinocchioModel(CAMERA_URDF_PATH))
    print(config.port, CAMERA_URDF_PATH.name, "实机导纳" if args.run else "只读估力")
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
        sys.exit(f"导纳中止 · {exc}")
