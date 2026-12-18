"""Stage 14 PWM 实验。默认只读，Run37 使用上游辨识参数和本机位置标定。"""
import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from config.robot_config import CAMERA_URDF_PATH
from so101.control.arm_impedance import JointReturn
from so101.control.current_loop import CurrentLoop
from so101.dynamics import SO101Dynamics
from so101.hardware.current_pwm import PwmBus, signed
from so101.hardware.movej import ArmConfig
from so101.hardware.position_loop import bounds, describe_servos
from so101.model.pinocchio_model import SO101PinocchioModel

CONFIG = ROOT / "config/local/movej.json"
CURRENT = ROOT / "config/local/current_pwm.json"


def identity(config_path, ids, phase, offsets):
    return dict(motor_ids=ids, phase=phase, offsets=offsets,
                movej_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
                urdf_sha256=hashlib.sha256(Path(CAMERA_URDF_PATH).read_bytes()).hexdigest())


def capture(path, metadata):
    # 只填入可读取的字段，不猜测驱动方向、力矩常数及安全工作区间。
    fields = dict(metadata, drive_sign=[None]*5, pitch_nm_per_sqrt_ma=[None]*3,
                  rotation_ma_per_nm=[None]*2, feed_ma=[[None, None] for _ in range(5)],
                  pwm_limit=[None]*5, current_limit_ma=[None]*5, voltage_v=[None]*2)
    with path.open("x", encoding="utf8") as stream:
        json.dump(fields, stream, indent=2)
    print(f"已记录硬件信息 {path}，空项需要本机标定。")


def load_calibration(path, config_path, ids, phase, offsets, *, profile="local"):
    if not path.exists():
        raise ValueError("缺少本机电流标定 config/local/current_pwm.json，保持只读")
    c = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(c, dict) or any(c.get(k) != v for k, v in identity(config_path, ids, phase, offsets).items()):
        raise ValueError("电流标定与硬件、相机模型或位置标定不匹配")
    if profile == "run37":
        from so101.control.run37 import parameters
        if list(ids) != [1, 2, 3, 4, 5] or list(phase) != [12]*5:
            raise ValueError("Run37 要求 ID 1~5 且 phase 均为 12")
        return dict(profile=profile, offsets=offsets, feed_ma=parameters("feed_ma.json"),
                    pwm_limit=[150]*5, current_limit_ma=[200]*5, voltage_v=[10., 12.6])
    c["profile"] = "local"
    for key, shape in (("drive_sign", (5,)), ("pitch_nm_per_sqrt_ma", (3,)),
                       ("rotation_ma_per_nm", (2,)), ("feed_ma", (5, 2)),
                       ("pwm_limit", (5,)), ("current_limit_ma", (5,)), ("voltage_v", (2,))):
        v = np.asarray(c[key])
        if v.shape != shape or v.dtype.kind not in "iuf" or not np.isfinite(v).all():
            raise ValueError(f"{key} 标定缺失或格式错误")
        if key == "drive_sign":
            if not np.isin(v, [-1, 1]).all():
                raise ValueError("驱动方向必须逐轴确认")
        elif np.any(v <= 0):
            raise ValueError(f"{key} 必须为正数")
        c[key] = v
    if (c["pwm_limit"].dtype.kind != "i" or max(c["pwm_limit"]) > 150
            or max(c["current_limit_ma"]) > 200 or not 0 < c["voltage_v"][0] < c["voltage_v"][1]):
        raise ValueError("检查 PWM、电流及电压范围")
    return c


def current_targets(torque, cal):
    # 俯仰轴采用 run37 的平方反算，旋转轴以本机标定的线性比例换算。
    ma = np.empty(5)
    ma[1:4] = np.sign(torque[1:4]) * (torque[1:4] / cal["pitch_nm_per_sqrt_ma"])**2
    ma[[0, 4]] = torque[[0, 4]] * cal["rotation_ma_per_nm"]
    ma *= cal["drive_sign"]
    return checked_current(ma, cal)


def checked_current(ma, cal):
    if not np.isfinite(ma).all() or np.any(np.abs(ma) >= cal["current_limit_ma"]):
        raise RuntimeError("请求电流超过本机限制")
    return ma


def validated_pose(frames, config, cal, lower, upper, pwm):
    counts = []
    for i, f in enumerate(frames):
        if (f.status or not 0 <= f.position < 4096 or f.temperature >= 60
                or not cal["voltage_v"][0] <= f.volts <= cal["voltage_v"][1]
                or not 0 <= f.ma < cal["current_limit_ma"][i]
                or abs(f.load) > cal["pwm_limit"][i]):
            raise RuntimeError(f"J{i+1} 反馈异常 {f}")
        counts.append((f.position - cal["offsets"][i]) % 4096 if pwm else f.position)
    q = config.decode(np.array(counts))
    if np.any((q < lower) | (q > upper)):
        raise RuntimeError("超出标定、硬件或模型关节范围")
    return q


def check_speed(rate, limit, label, elapsed):
    axis = int(np.argmax(abs(rate)))
    speed = np.rad2deg(rate[axis])
    if abs(speed) > limit:
        raise RuntimeError(f"{label}超限 · J{axis+1} {speed:+.2f}°/s，"
                           f"限制 {limit:g}°/s，启动后 {elapsed:.3f}s")


def speed_limit(push, elapsed):
    # Run37 记录中手推阶段速度峰值 37.66°/s。接管阶段保留原限速。
    return 40 if push and elapsed >= 1.0 else 26


def experiment(bus, config, dynamics, cal, seconds, *, push=False):
    lower, upper = bounds(bus.port, config, dynamics.robot)
    q0 = validated_pose(bus.feedback(), config, cal, lower, upper, False)
    run37 = cal.get("profile") == "run37"
    if run37:
        from so101.control.run37 import Run37
        law = Run37(np.rad2deg(q0), camera=True)
        checked_current(law.targets(np.rad2deg(q0), .004), cal)
    else:
        x0 = dynamics.robot.forward_kinematics(q0)["position"].copy()
        current_targets(dynamics.gravity_compensation_torque(q0), cal)
        law = JointReturn()
    loops = [CurrentLoop(pair, int(cap)) for pair, cap in zip(cal["feed_ma"], cal["pwm_limit"], strict=True)]
    missing = np.zeros(5)
    history = deque(maxlen=9)
    velocity = np.zeros(5)
    previous = q0.copy()

    def verify_off(frames):
        q = validated_pose(frames, config, cal, lower, upper, True)
        if any(f.load or f.ma for f in frames) or np.max(abs(q - q0)) > np.deg2rad(0.27):
            raise RuntimeError("切换后反馈未清零或原始位置偏移不匹配")

    with bus.session(verify_off) as start:
        last = deadline = start
        count = 0
        while True:
            while time.perf_counter() < deadline:
                pass
            before = time.perf_counter()
            frames = bus.feedback(active=True)
            now = time.perf_counter()
            stamp = (before + now) / 2
            dt = stamp - last if count else 0.004
            if now - start >= seconds:
                break
            if not 0 < dt <= 0.008 or now - last > 0.008:
                raise RuntimeError("PWM 反馈周期超时")
            q = validated_pose(frames, config, cal, lower, upper, True)
            history.append((stamp, q))
            if np.max(abs(q - previous)) > np.deg2rad(75 * dt + 0.3):
                raise RuntimeError("实测角度跳变")
            velocity += (q - previous - dt * velocity) / (0.030 + dt)
            limit = speed_limit(run37 and push, now - start)
            if len(history) == 9:
                t = np.array([s - stamp for s, _ in history])
                t -= t.mean()
                rate = t @ np.array([p - q for _, p in history]) / (t @ t)
                check_speed(rate, limit, "九帧速度", now - start)
            check_speed(velocity, limit, "滤波速度", now - start)
            if run37:
                target = checked_current(law.targets(np.rad2deg(q), dt), cal)
            else:
                x = dynamics.robot.forward_kinematics(q)["position"]
                j = dynamics.robot.compute_position_jacobian(q)
                torque = dynamics.gravity_compensation_torque(q) + law.torque(q - q0, velocity, x - x0, j)
                target = current_targets(torque, cal)
            out = []
            for i, (loop, f) in enumerate(zip(loops, frames, strict=True)):
                missing[i] = missing[i] + dt if abs(loop.last) >= 30 and f.ma == 0 else 0.
                if missing[i] >= 0.08:
                    raise RuntimeError(f"J{i+1} 持续驱动但电流无反馈")
                out.append(loop.step(target[i], f.load, f.ma, dt))
            if time.perf_counter() - last > 0.008:
                raise RuntimeError("指令过期")
            bus.pwm(out)
            last, previous = stamp, q
            deadline = before + 0.004
            count += 1
    print(f"完成 {count} 帧，已清零、断使能并回读确认位置模式。")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=["local", "run37"], default="local",
                        help="run37 使用上游五轴阻抗和电流参数，保留本机编码器偏移")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="五轴 PWM，要求夹具支撑，退出断使能")
    mode.add_argument("--capture-config", action="store_true", help="只读采集硬件信息并新建本地标定模板")
    parser.add_argument("--seconds", type=float, default=2.0, help="实验时间 0.1~200 秒，默认 2 秒")
    parser.add_argument("--push", action="store_true", help="Run37 有人手推实验，首秒后速度停机阈值为 40°/s")
    args = parser.parse_args(argv)
    if args.push and (not args.run or args.profile != "run37"):
        parser.error("--push 仅适用于 --profile run37 --run")
    if not 0.1 <= args.seconds <= 200:
        parser.error("实验时间须为 0.1~200 秒")
    config = ArmConfig.load(CONFIG)
    dynamics = SO101Dynamics(SO101PinocchioModel(CAMERA_URDF_PATH))
    import serial
    with serial.Serial(config.port, 1_000_000, timeout=0.008, write_timeout=0.008) as port:
        port.reset_input_buffer()
        describe_servos(port, config)
        bus = PwmBus(port, config.ids)
        phase = bus.words(18)
        words = bus.words(31, 2)
        if any(v >= 8192 for v in words):
            raise RuntimeError("偏移寄存器格式异常")
        offsets = [((v & 2047) + (v >> 12) * 2048) * (-1 if v & 2048 else 1) for v in words]
        print("phase", phase, "offsets", offsets, "enabled", bus.words(40))
        print("movej_sha256", hashlib.sha256(CONFIG.read_bytes()).hexdigest())
        print("urdf_sha256", hashlib.sha256(Path(CAMERA_URDF_PATH).read_bytes()).hexdigest())
        times = []
        frames = []
        for _ in range(100):
            t = time.perf_counter()
            # 与闭环相同的包长，避免低估 USB 和总线耗时。
            data = bus.read(33, 38)
            times.append(time.perf_counter() - t)
            frames.append([signed(int.from_bytes(b[-2:], "little"), 32768)*6.5 for b in data])
        current = np.array(frames)
        print("电流范围(mA)", current.min(axis=0), current.max(axis=0),
              "同步读耗时中位/最大(ms)", np.median(times)*1000, max(times)*1000)
        if args.capture_config:
            capture(CURRENT, identity(CONFIG, config.ids, phase, offsets))
            return
        if not args.run and args.profile == "local":
            return
        cal = load_calibration(CURRENT, CONFIG, config.ids, phase, offsets, profile=args.profile)
        if args.profile == "run37":
            if np.any(config.signs != 1) or bus.words(0, 2) != [3 + (10 << 8)]*5:
                raise RuntimeError("Run37 要求五轴编码器方向为 +1、固件为 3.10")
            print("Run37 使用上游电流参数和负向驱动映射，未验证本机极性和电流响应。")
            if not args.run:
                from so101.control.run37 import Run37
                q = validated_pose(bus.feedback(), config, cal, *bounds(port, config, dynamics.robot), False)
                law = Run37(np.rad2deg(q), camera=True)
                print("只读估算保持电流(mA)", checked_current(law.targets(np.rad2deg(q), .004), cal))
                return
        if (max(times) >= 0.008 or np.median(times) >= 0.004 or any(p & 32 for p in phase)
                or not all(v & 4 for v in bus.words(19))):
            raise RuntimeError("总线时序、电流反馈配置或过热保护不符合要求")
        print("五轴 PWM 试验，必须有外部支撑，结束时全部断使能。")
        experiment(bus, config, dynamics, cal, args.seconds, push=args.push)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("中断，检查五轴断使能和位置模式。")
    except (ValueError, KeyError, RuntimeError, OSError, np.linalg.LinAlgError) as exc:
        sys.exit(f"PWM 中止 · {exc}")
