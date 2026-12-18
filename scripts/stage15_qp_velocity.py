"""Stage 15 · 不带参数打开 QP 工作台。命令行参数用于双正弦演示，--run 才发送目标。"""
import argparse
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from config.robot_config import CAMERA_URDF_PATH
from so101.control.qp.velocity_qp import (
    desired_cartesian_trajectory, singularity_speed_scale, solve_velocity_qp,
)
from so101.hardware.movej import ArmConfig, MOVEL, MotionLimits, plan_motion
from so101.motion import SO101MotionPlanner
from so101.hardware.position_loop import (
    checked_target, describe_servos, enable_at_rest, prepare_position, snapshot,
)
from so101.hardware.sts3215 import write_goals
from so101.model.pinocchio_model import SO101PinocchioModel

PERIOD = 0.02
MAX_JOINT_SPEED = np.deg2rad(25)
MAX_REFERENCE_SPEED = 0.050  # m/s
MAX_TASK_SPEED = 0.060  # m/s
BOX = 0.030


class MotionReference:
    """Plan the complete sequence before enabling. Sample in joint and task space."""

    def __init__(self, robot, start, targets, method, limits, lower, upper, cancel=None):
        planner = SO101MotionPlanner(robot)
        limits = MotionLimits(np.minimum(limits.velocity, MAX_JOINT_SPEED),
                              np.minimum(limits.acceleration, np.deg2rad(60)), limits.jerk)
        self.joint_task = method != MOVEL
        self.ends = []
        times, poses = [0.], [start.copy()]
        for number, goal in targets:
            if cancel:
                cancel()
            if np.allclose(poses[-1], goal):
                continue
            try:
                traj = plan_motion(planner, poses[-1], goal, method, limits)
                if traj is None:
                    continue
                if np.any((traj.q < lower) | (traj.q > upper)):
                    raise ValueError("规划轨迹超出关节限位")
                # Slow the whole segment uniformly to preserve its time law.
                xyz = np.array([robot.forward_kinematics(q)["position"].copy() for q in traj.q])
                speeds = np.linalg.norm(np.diff(xyz, axis=0), axis=1) / np.diff(traj.t)
                stretch = max(1., np.max(speeds) / MAX_REFERENCE_SPEED)
                if (not np.isfinite(speeds).all() or np.any(np.diff(traj.t) <= 0)
                        or times[-1] + stretch * traj.duration > 59.5):
                    raise ValueError("参考轨迹无效或含末端稳定时间超过 60 秒")
                times.extend(times[-1] + stretch * traj.t[1:])
                poses.extend(traj.q[1:])
                self.ends.append((number, times[-1]))
            except (RuntimeError, ValueError) as exc:
                raise ValueError(f"点位 {number or 1} · {exc}") from exc
        if not self.ends:
            raise ValueError("目标与起点相同，请调整目标")
        self.t = np.asarray(times)
        self.q = np.asarray(poses)
        self.duration = self.t[-1] + .5

    def segment(self, t):
        return next((number for number, end in self.ends if t < end), self.ends[-1][0])

    def sample(self, t):
        i = np.clip(np.searchsorted(self.t, t, side="right"), 1, len(self.t)-1)
        if t >= self.t[-1]:
            return self.q[-1], np.zeros(5)
        v = (self.q[i] - self.q[i-1]) / (self.t[i] - self.t[i-1])
        return self.q[i-1] + (t - self.t[i-1]) * v, v


class MotionTracker:
    def __init__(self, robot, config, lower, upper, q, expected, *, limits=None):
        self.robot, self.config = robot, config
        self.lower, self.upper = lower, upper
        self.q0 = q.copy()
        self.x0 = self.position(q)
        # 保留已使能轴的持位偏差，浮点积分避免低速指令被编码器量化吞掉。
        self.command = config.decode(expected) if config else q.copy()
        self.bias = self.command - q
        self.velocity = np.zeros(5)
        limits = config.limits if config else limits
        self.vmax = np.minimum(limits.velocity, MAX_JOINT_SPEED)
        self.amax = np.minimum(limits.acceleration, np.deg2rad(60))
        for pose in (q, self.command):
            if np.any((pose < lower) | (pose > upper)):
                raise ValueError("起点或持位目标超出关节限位，请调整起点")

    def position(self, q):
        return self.robot.forward_kinematics(q)["position"].copy()


class Tracker(MotionTracker):
    label = "QP"
    fixed_step = False

    def step(self, q, t, dt, path=None):
        x = self.position(q)
        if path is None:
            ref, feed = desired_cartesian_trajectory(t, self.x0)
            center, posture = self.x0, self.q0
        else:
            posture, qd = path.sample(t)
            ref = center = self.position(posture)
            feed = self.robot.compute_position_jacobian(posture) @ qd
        if np.any(abs(x - center) > BOX):
            raise RuntimeError("实测末端超出 QP 工作区 ±30 mm")
        speed = feed + 2 * (ref - x)
        speed /= max(1., np.linalg.norm(speed) / MAX_TASK_SPEED)
        jac = self.robot.compute_position_jacobian(q)
        speed, sigma, scale = singularity_speed_scale(jac, speed)
        if not np.isfinite(sigma) or scale <= 0:
            raise RuntimeError(f"接近奇异位形，最小奇异值 {sigma:.5f}，请调整起点")
        # Joint tracking also handles wrist roll and in-place rotation.
        if path is not None and path.joint_task:
            speed = np.r_[speed, .2 * scale * (qd + 4 * (posture - q))]
            jac = np.vstack((jac, .2 * np.eye(5)))
        # Keep Cartesian constraints on XYZ only, independent of task dimension.
        extra = np.vstack((np.eye(5), jac[:3]))
        offset = center - x
        v, result = solve_velocity_qp(
            jacobian=jac, desired_velocity=speed, q=q, qdot_previous=self.velocity,
            dt=dt, q_min=self.lower, q_max=self.upper, qdot_max=self.vmax,
            qddot_max=self.amax, q_reference=posture, joint_margin=0.0,
            extra_A=extra,
            extra_lower=np.r_[self.lower - self.command, offset - BOX + .003] / dt,
            extra_upper=np.r_[self.upper - self.command, offset + BOX - .003] / dt,
            polishing=False)
        if result.status.lower() != "solved" or not np.isfinite(v).all():
            raise RuntimeError(f"QP 求解异常 {result.status}")
        self.command += dt * v
        self.velocity = v
        raw = (checked_target(self.config, self.lower, self.upper, q, self.command)
               if self.config else self.command.copy())
        return raw, np.linalg.norm(ref - x) * 1000, sigma


def run(port, config, robot, seconds, active, *, motion=None, cancel=None, feedback=None,
        tracker_type=Tracker):
    def check_stop():
        if cancel is not None and cancel.is_set():
            raise RuntimeError("已停止发送，舵机可能仍保持最后目标")

    initial = prepare_position(port, config, robot)
    lower, upper, q0, states, expected = initial
    path = None
    if motion is not None:
        targets, method = motion
        path = MotionReference(robot, q0, targets, method, config.limits, lower, upper, check_stop)
        seconds = path.duration
    preview = tracker_type(robot, config, lower, upper, q0, expected)
    q = q0
    peak, minimum = 0., np.inf
    for t in np.arange(0, seconds, PERIOD):
        check_stop()
        raw, error, sigma = preview.step(q, t, PERIOD, path)
        q = config.decode(raw) - preview.bias
        peak, minimum = max(peak, error), min(minimum, sigma)
    print("起点 XYZ (mm)", (preview.x0 * 1000).round(2),
          f"理想跟随预测最大误差 {peak:.2f} mm，最小奇异值 {minimum:.4f}")
    if not active:
        print("只读预览完成，未写入舵机。")
        return

    # 预演可能耗时，禁止用过期起点接管。
    lo, hi, q, after, goals = prepare_position(port, config, robot)
    if (not np.array_equal(lo, lower) or not np.array_equal(hi, upper)
            or not np.array_equal(goals, expected) or np.max(abs(q - q0)) > np.deg2rad(.3)
            or [s.enabled for s in states] != [s.enabled for s in after]):
        raise RuntimeError("预演期间起点、限位或使能状态变化")
    tracker = tracker_type(robot, config, lower, upper, q, expected)
    check_stop()
    enable_at_rest(port, config, lower, upper, q, after, expected)
    start = last = time.perf_counter()
    peak = 0.
    count = 0
    while True:
        check_stop()
        time.sleep(max(0., last + PERIOD - time.perf_counter()))
        q, _ = snapshot(port, config, lower, upper, expected)
        now = time.perf_counter()
        if now - last > .04:
            raise RuntimeError("反馈周期超过 40 ms")
        # Fixed-step controllers advance one model interval per accepted sample.
        elapsed = count * PERIOD if tracker.fixed_step else now - start
        if feedback:
            feedback(q, min(1., elapsed / seconds), path.segment(elapsed) if path else None)
        if elapsed >= seconds:
            break
        raw, error, _ = tracker.step(q, elapsed, PERIOD if tracker.fixed_step else now - last, path)
        check_stop()
        if time.perf_counter() - last > .04:
            raise RuntimeError(f"{tracker.label} 指令过期")
        if not np.array_equal(raw, expected):
            write_goals(port, config.ids, raw)
            expected = raw
        count += 1
        peak = max(peak, error)
        last = now
    print(f"完成 {count} 帧，实测最大跟踪误差 {peak:.2f} mm，保持最后目标。")
    if path is not None:
        error = np.linalg.norm(tracker.position(q) - tracker.position(path.q[-1])) * 1000
        return f"{tracker.label} 结束 · 末端偏差 {error:.2f} mm · 峰值 {peak:.2f} mm · 保持最后目标"


def main(argv=None):
    if not (sys.argv[1:] if argv is None else argv):
        from scripts.stage15_qp_workbench import launch
        return launch()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="原双正弦轨迹只读预演，配合 --run 执行")
    parser.add_argument("--run", action="store_true", help="使能并执行位置控制")
    parser.add_argument("--seconds", type=float, default=10.)
    args = parser.parse_args(argv)
    if not .1 <= args.seconds <= 60:
        parser.error("实验时间范围 0.1–60 秒")
    config = ArmConfig.load(ROOT / "config/local/movej.json")
    robot = SO101PinocchioModel(CAMERA_URDF_PATH)
    import serial
    with serial.Serial(config.port, 1_000_000, timeout=.1, write_timeout=.1) as port:
        port.reset_input_buffer()
        describe_servos(port, config)
        run(port, config, robot, args.seconds, args.run)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("已停止发送，舵机可能仍保持最后目标。")
    except (OSError, RuntimeError, ValueError, KeyError, np.linalg.LinAlgError) as exc:
        sys.exit(f"QP 中止 · {exc}，舵机可能仍保持最后目标。")
