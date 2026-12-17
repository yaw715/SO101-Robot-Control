"""SO-101 五轴位置控制。对外单位为 rad、s，串口层只传原始计数。"""

from contextlib import contextmanager
from dataclasses import dataclass
import json
import time

import numpy as np

from config.hardware_mapping import ENCODER_COUNTS_PER_REVOLUTION
from config.robot_config import ARM_JOINT_NAMES
from .encoder_mapping import encoder_to_joint_position, joint_position_to_encoder


PERIOD = 0.02
RESOLUTION = ENCODER_COUNTS_PER_REVOLUTION
MAX_LAG = np.deg2rad(5)
GOAL_TOLERANCE = np.deg2rad(1)
ARRIVAL_TIMEOUT = 4.0
FOLLOW_TIMEOUT = 0.5
MOVEL = "movel_s_curve"
MOVEL_POSE = "movel_full_pose_s_curve"
LINEAR_METHODS = (MOVEL, MOVEL_POSE)


@dataclass
class MotionLimits:
    velocity: np.ndarray
    acceleration: np.ndarray
    jerk: np.ndarray


def plan_movej(planner, start, goal, method, limits):
    """四种方法共用 MoveJ。由多项式的一至三阶导数峰值确定最短时长。"""
    distance = np.abs(np.asarray(goal) - start)
    if np.allclose(start, goal):
        raise ValueError("起点与目标相同，请先调整关节角度")
    # 避免配置单位错误导致预分配过大的轨迹数组。
    if (np.max(distance / limits.velocity) > 600
            or np.max(distance / limits.acceleration) > 600**2
            or np.max(distance / limits.jerk) > 600**3):
        raise ValueError("预计运动时间过长，请检查限值和单位")
    duration = None
    if method in ("cubic", "quintic"):
        v, a, j = (1.5, 6, 12) if method == "cubic" else (1.875, 10 / np.sqrt(3), 60)
        duration = max(
            0.5,
            np.max(v * distance / limits.velocity),
            np.sqrt(np.max(a * distance / limits.acceleration)),
            np.cbrt(np.max(j * distance / limits.jerk)),
        )
    return planner.movej(
        start, goal, method=method, duration=duration, dt=PERIOD,
        velocity_limits=limits.velocity, acceleration_limits=limits.acceleration,
        jerk_limits=limits.jerk,
    )


def plan_motion(planner, start, goal, method, limits):
    """从示教关节角提取目标位置或完整位姿，返回实际求解的关节轨迹。"""
    if method not in LINEAR_METHODS:
        return plan_movej(planner, start, goal, method, limits)
    target = planner.robot.forward_kinematics(goal)
    origin = planner.robot.forward_kinematics(start)
    distance = np.linalg.norm(target["position"] - origin["position"])
    options = dict(
        dt=PERIOD,
        joint_velocity_limits=limits.velocity,
        joint_acceleration_limits=limits.acceleration,
        joint_jerk_limits=limits.jerk,
    )
    if method == MOVEL_POSE:
        # 位置相同仍可能需要原地旋转。
        rotation_chord = np.linalg.norm(target["rotation"] - origin["rotation"])
        angle = 2 * np.arcsin(min(1.0, rotation_chord / np.sqrt(8)))
        if distance < 1e-9 and angle < 1e-9:
            return None
        # 短段过密采样会让连续 IK 重复返回上一解，产生虚高的加加速度。
        # 按约 2 mm 或 1° 划分几何路径，保留原规划器的误差和关节限值检查。
        intervals = int(np.clip(np.ceil(max(distance / 0.002, np.rad2deg(angle))), 6, 100))
        trajectory = planner.movel_pose(
            start, target["position"], target["rotation"], num_path_points=intervals + 1, **options
        )
        if not np.isfinite(trajectory.metadata["max_orientation_error"]):
            raise ValueError("MoveL 姿态规划误差无效")
    else:
        if distance < 1e-4:
            return None
        trajectory = planner.movel(start, target["position"], **options)
    error = trajectory.metadata["max_cartesian_error"]
    if not np.isfinite(error) or error > 0.001 or not np.isfinite(trajectory.q).all():
        raise ValueError("MoveL 直线规划误差超过 1 mm 或逆解无效")
    return trajectory


@dataclass
class ArmConfig:
    port: str
    ids: list[int]
    reference_counts: np.ndarray
    reference_q: np.ndarray
    signs: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    limits: MotionLimits
    goal_tolerance: float = GOAL_TOLERANCE

    @classmethod
    def load(cls, path, *, rate_prefix=""):
        values = json.loads(path.read_text(encoding="utf-8-sig"))

        def vector(key, integer=False):
            items = values[key]
            types = (int,) if integer else (int, float)
            if not isinstance(items, list) or len(items) != 5 or any(type(x) not in types for x in items):
                raise ValueError(f"{key} 需要五个已标定的数值")
            if not np.isfinite(items).all():
                raise ValueError(f"{key} 含有无效值")
            return np.array(items)

        port = values["port"]
        ids = vector("motor_ids", integer=True)
        if not isinstance(port, str) or not port.strip() or len(set(ids)) != 5 or np.any((ids < 1) | (ids > 253)):
            raise ValueError("请检查串口和五个独立的舵机 ID")
        counts = vector("reference_counts", integer=True)
        lower = vector("min_counts", integer=True)
        upper = vector("max_counts", integer=True)
        signs = vector("signs", integer=True)
        if not np.isin(signs, [-1, 1]).all():
            raise ValueError("signs 只能是 1 或 -1")
        if not np.all((0 <= lower) & (lower < upper) & (upper < RESOLUTION)
                      & (lower <= counts) & (counts <= upper)):
            raise ValueError("请检查参考计数及单圈上下限")
        if np.any(np.maximum(counts - lower, upper - counts) >= RESOLUTION / 2):
            raise ValueError("标定范围距参考位必须小于半圈")
        # 专用限值只对显式请求该前缀的控制器生效，旧配置按轴组回退到通用值。
        rates = [vector(rate_prefix + key if rate_prefix + key in values else key)
                 for key in ("velocity_deg_s", "acceleration_deg_s2", "jerk_deg_s3")]
        if np.any(np.array(rates) <= 0):
            raise ValueError("运动限值必须为正数")
        tolerance = values.get("goal_tolerance_deg", float(np.rad2deg(GOAL_TOLERANCE)))
        if type(tolerance) not in (int, float) or not 0 < tolerance < np.rad2deg(MAX_LAG):
            raise ValueError("goal_tolerance_deg 必须大于 0° 且小于 5°")
        return cls(port.strip(), ids.tolist(), counts, np.deg2rad(vector("reference_deg")),
                   signs, lower, upper, MotionLimits(*np.deg2rad(rates)), np.deg2rad(tolerance))

    def decode(self, counts):
        if np.any((counts < self.lower) | (counts > self.upper)):
            raise ValueError("实测位置超出标定范围")
        return encoder_to_joint_position(
            counts, self.reference_counts, self.reference_q, self.signs, RESOLUTION
        )

    def encode(self, q):
        raw = joint_position_to_encoder(
            q, self.reference_counts, self.reference_q, self.signs, RESOLUTION
        )
        if np.any((raw < self.lower) | (raw > self.upper)):
            raise ValueError("轨迹超出标定范围")
        return raw


@contextmanager
def open_bus(port, ids):
    # 仿真模式无需安装 LeRobot，也不打开串口。
    from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus

    motors = {
        name: Motor(motor_id, "sts3215", MotorNormMode.RANGE_M100_100)
        for name, motor_id in zip(ARM_JOINT_NAMES, ids, strict=True)
    }
    bus = SerialMotorsBus(port=port, motors=motors)
    bus.connect()
    try:
        yield bus
    finally:
        bus.disconnect(disable_torque=False)


def read_register(bus, register):
    result = bus.sync_read(register, ARM_JOINT_NAMES, normalize=False)
    return np.array([result[name] for name in ARM_JOINT_NAMES])


def write_position(bus, raw):
    bus.sync_write("Goal_Position", dict(zip(ARM_JOINT_NAMES, raw.tolist())), normalize=False)


def hold_position(bus, raw):
    write_position(bus, raw)
    if not np.array_equal(read_register(bus, "Goal_Position"), raw):
        raise RuntimeError("舵机目标回读不一致")


def read_position(bus, config, planner):
    raw = read_register(bus, "Present_Position")
    q = config.decode(raw)
    if np.any((q < planner.lower_limits) | (q > planner.upper_limits)):
        raise ValueError("实测角度超出模型限位，请检查标定")
    return q


def check_servos(bus):
    if np.any(read_register(bus, "Operating_Mode") != 0):
        raise RuntimeError("需要五个舵机均处于位置模式")
    if np.any(read_register(bus, "Status") != 0):
        raise RuntimeError("舵机状态异常，请检查供电、温度和负载")
    if np.any(read_register(bus, "Moving") != 0):
        raise RuntimeError("机械臂仍在移动，请静止后重试")


def check_running(bus):
    if np.any(read_register(bus, "Status") != 0):
        raise RuntimeError("舵机状态异常")
    if np.any(read_register(bus, "Torque_Enable") != 1):
        raise RuntimeError("舵机扭矩已关闭")


def tracking_fault(reason, target, measured):
    axis = int(np.argmax(np.abs(target - measured)))
    return RuntimeError(
        f"{reason} · J{axis + 1} {ARM_JOINT_NAMES[axis]} "
        f"指令 {np.rad2deg(target[axis]):.2f}°，实测 {np.rad2deg(measured[axis]):.2f}°，"
        f"偏差 {np.rad2deg(abs(target[axis] - measured[axis])):.2f}°"
    )


def execute_motion(bus, config, planner, goal, method, cancel, confirm, feedback, *, skip_reached=False):
    """传入 confirm=None 可直接执行。停止或异常时尽力保持实测位置。"""
    check_servos(bus)
    start = read_position(bus, config, planner)
    if method not in LINEAR_METHODS:
        raw_goal = config.encode(goal)
        if skip_reached and np.array_equal(config.encode(start), raw_goal):
            feedback(start, 1.0)
            return not cancel.is_set()
    trajectory = plan_motion(planner, start, goal, method, config.limits)
    if trajectory is None:
        if not skip_reached:
            if method == MOVEL_POSE:
                raise ValueError("MoveL 目标位姿与起点相同")
            raise ValueError("MoveL 末端位移不足 0.1 mm，请调整目标位置")
        feedback(start, 1.0)
        return not cancel.is_set()
    goal = trajectory.q[-1]
    targets = config.encode(trajectory.q)
    if np.array_equal(targets[0], targets[-1]):
        if skip_reached:
            feedback(start, 1.0)
            return not cancel.is_set()
        raise ValueError("目标与当前位置相同")
    if cancel.is_set() or (confirm is not None and not confirm(start, goal, trajectory.duration)):
        return False

    check_servos(bus)
    lower = read_register(bus, "Min_Position_Limit")
    upper = read_register(bus, "Max_Position_Limit")
    if np.any((targets < lower) | (targets > upper)):
        raise ValueError("轨迹超出舵机寄存器限位")
    current = read_position(bus, config, planner)
    if np.max(np.abs(current - start)) > np.deg2rad(0.5):
        raise RuntimeError("规划期间起点发生变化，请重新规划")
    if cancel.is_set():
        return False

    complete = False
    try:
        # 先覆盖旧目标并读回，防止使能时跳向上一次的目标。
        hold_position(bus, config.encode(current))
        if cancel.is_set():
            return False
        enabled = read_register(bus, "Torque_Enable")
        if cancel.is_set():
            return False
        if np.any(enabled != 1):
            bus.enable_torque(ARM_JOINT_NAMES)
        if not np.all(read_register(bus, "Torque_Enable") == 1):
            raise RuntimeError("舵机使能失败")

        # 先检查上次已经发出的目标，再决定能否推进整条五轴轨迹。
        # 按编码器量化后的实际指令比较，避免提前拿下一周期的目标判错。
        sent = current
        last_cycle = time.monotonic()
        for index in range(1, len(targets)):
            next_q = config.decode(targets[index])
            interval = trajectory.t[index] - trajectory.t[index - 1]
            deadline = last_cycle + interval + FOLLOW_TIMEOUT
            while True:
                if cancel.wait(max(0, last_cycle + interval - time.monotonic())):
                    return False
                current = read_position(bus, config, planner)
                feedback(current, trajectory.t[index - 1] / trajectory.duration)
                if np.max(np.abs(sent - current)) > MAX_LAG:
                    raise tracking_fault("跟踪误差超过 5°", sent, current)
                waiting = np.max(np.abs(next_q - current)) > MAX_LAG
                if waiting or index % 5 == 0:
                    check_running(bus)
                now = time.monotonic()
                if now - last_cycle > 0.2:
                    raise RuntimeError("控制周期超时")
                if cancel.is_set():
                    return False
                if not waiting:
                    break
                if now >= deadline:
                    raise tracking_fault("跟踪误差持续过大，等待舵机超时", sent, current)
                # 保持原目标，让滞后的关节跟上，不跳过轨迹点。
                last_cycle = now
                interval = PERIOD
            last_cycle = now
            write_position(bus, targets[index])
            sent = next_q

        deadline = time.monotonic() + ARRIVAL_TIMEOUT
        settled_since = None
        while True:
            if cancel.wait(PERIOD):
                return False
            current = read_position(bus, config, planner)
            feedback(current, 1.0)
            check_running(bus)
            if np.max(np.abs(sent - current)) > MAX_LAG:
                raise tracking_fault("跟踪误差超过 5°", sent, current)
            moving = np.flatnonzero(read_register(bus, "Moving"))
            error = np.abs(current - sent)
            if cancel.is_set():
                return False
            now = time.monotonic()
            within = np.all(error <= config.goal_tolerance)
            if moving.size or not within:
                settled_since = None
            elif settled_since is None:
                settled_since = now
            elif now - settled_since >= 0.1:
                complete = True
                return True
            if now >= deadline:
                state = "五轴已停"
                if moving.size:
                    state = "Moving 未清零 " + "、".join(f"J{i+1}" for i in moving)
                elif within:
                    state = "停稳时间不足 0.1 秒"
                if within:
                    raise RuntimeError(f"到位超时 · 位置误差已达标 · {state}")
                tolerance = np.rad2deg(config.goal_tolerance)
                raise tracking_fault(f"到位超时 · {state} · 容差 {tolerance:g}°", sent, current)
    finally:
        if not complete:
            try:
                hold_position(bus, config.encode(read_position(bus, config, planner)))
            except Exception as exc:
                raise RuntimeError(f"无法确认保持位置，请检查真机和供电：{exc}") from exc


# 兼容已有 MoveJ 调用方。
execute_movej = execute_motion
