"""Stage 12/13 共用的 STS3215 位置模式检查与使能顺序。"""

import numpy as np

from config.robot_config import ARM_JOINT_NAMES
from .movej import MAX_LAG, tracking_fault
from .sts3215 import enable_position, read_bytes, read_identity, read_position_state, write_goals


def describe_servos(port, config):
    for name, motor_id in zip(ARM_JOINT_NAMES, config.ids, strict=True):
        model, major, minor, mode, enabled = read_identity(port, motor_id)
        print(f"{name:14} ID={motor_id} model={model} firmware={major}.{minor} "
              f"mode={mode} torque_enable={enabled}")
        if mode not in (0, 1, 2):
            raise RuntimeError(f"ID={motor_id} 模式 {mode} 无法确认绝对位置语义")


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


def snapshot(port, config, lower, upper, expected=None, *, j1_damping=False):
    states = [read_position_state(port, motor, damping=j1_damping and index == 0)
              for index, motor in enumerate(config.ids)]
    raw = np.array([s.position for s in states])
    q = config.decode(raw)
    if np.any((q < lower) | (q > upper)):
        raise RuntimeError("实测位置超出限位交集")
    if expected is not None:
        start = 1 if j1_damping else 0
        if not all(s.enabled == 1 for s in states[start:]):
            raise RuntimeError("扭矩使能状态变化")
        if not np.array_equal([s.goal for s in states[start:]], expected[start:]):
            raise RuntimeError("位置指令回读不一致，已停止跟随")
        sent = config.decode(expected)
        if j1_damping:
            sent[0] = q[0]
        if np.any(np.abs(q - sent) > MAX_LAG):
            raise tracking_fault("位置跟踪误差超过 5°", sent, q)
    return q, states


def prepare_position(port, config, robot):
    lower, upper = bounds(port, config, robot)
    q, states = snapshot(port, config, lower, upper)
    if any(s.moving for s in states):
        raise RuntimeError("请先托稳并静止机械臂")
    # 保留已使能轴的保持指令。未使能轴先将原目标覆盖为实测位置。
    expected = np.array([s.goal if s.enabled else s.position for s in states])
    goal = config.decode(expected)
    if np.any((goal < lower) | (goal > upper) | (np.abs(goal - q) > MAX_LAG)):
        raise RuntimeError("原位置指令越界或与实测位置偏差过大")
    return lower, upper, q, states, expected


def enable_at_rest(port, config, lower, upper, q, states, expected):
    off = [i for i, s in zip(config.ids, states) if not s.enabled]
    if off:
        write_goals(port, config.ids, expected)
        check, after = snapshot(port, config, lower, upper)
        if (not np.array_equal([s.goal for s in after], expected)
                or np.any(np.abs(check - q) > np.deg2rad(0.3))
                or any(s.moving for s in after)):
            raise RuntimeError("使能前目标回读失败或机械臂未静止")
        enable_position(port, off)


def checked_target(config, lower, upper, q, command):
    raw = config.encode(command)
    target = config.decode(raw)
    if np.any((target < lower) | (target > upper)):
        raise RuntimeError("量化后目标越界")
    if np.any(np.abs(target - q) > MAX_LAG):
        raise tracking_fault("目标偏差超过 5°", target, q)
    return raw
