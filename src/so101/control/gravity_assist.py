"""用位置环近似重力补偿。关节角使用 rad，力矩使用 N·m。"""

import numpy as np


class GravityAssist:
    """每轴独立启动拖动。停稳后固定位置目标，避免把补偿量逐帧积分。"""

    RAMP = 1.0
    SETTLE = 0.25

    def __init__(self, q, goal, velocity, stiffness, gain, max_offset, deadband):
        self.stiffness = np.asarray(stiffness, dtype=float)
        if (self.stiffness.shape != (5,) or not np.isfinite(self.stiffness).all()
                or np.any(self.stiffness <= 0)):
            raise ValueError("五轴等效刚度必须为正的有限数值，单位 N·m/rad")
        if not (0 <= gain <= 1 and 0 < max_offset <= np.deg2rad(3)
                and 0 < deadband <= np.deg2rad(3)):
            raise ValueError("补偿比例须在 0~1，偏置上限和拖动死区须在 (0, 3°]")
        self.factor = gain / self.stiffness
        self.max_offset = max_offset
        self.deadband = deadband
        self.velocity = np.minimum(velocity, np.deg2rad(25))
        self.initial = q.copy()
        self.initial_goal = goal.copy()
        self.command = goal.copy()
        self.rest = q.copy()
        self.residual = np.zeros(5)
        self.last_motion = q.copy()
        self.quiet = np.zeros(5)
        self.dragging = np.zeros(5, dtype=bool)
        self.elapsed = 0.0

    def offset(self, gravity):
        return np.clip(gravity * self.factor, -self.max_offset, self.max_offset)

    def step(self, q, gravity, dt):
        if not 0 < dt <= 0.1 or not np.isfinite(q).all() or not np.isfinite(gravity).all():
            raise RuntimeError("控制周期超时或反馈无效")
        self.elapsed += dt
        bias = self.offset(gravity)
        if self.elapsed <= self.RAMP + self.SETTLE:
            # 从原有指令平滑过渡，启动期间不将机械臂自身的响应视为拖动。
            ratio = min(self.elapsed / self.RAMP, 1.0)
            desired = self.initial_goal + ratio * (self.initial + bias - self.initial_goal)
            self.rest = q.copy()
            # 停稳时实测到的位置环静差，抵消刚度估算不准导致的持续爬行。
            self.residual = self.command - q - bias
            self.last_motion = q.copy()
        else:
            moved = np.abs(q - self.last_motion) >= np.deg2rad(0.18)
            self.last_motion[moved] = q[moved]
            self.quiet = np.where(moved, 0.0, self.quiet + dt)
            self.dragging |= np.abs(q - self.rest) >= self.deadband
            stopped = self.dragging & (self.quiet >= self.SETTLE)
            self.rest[stopped] = q[stopped]
            self.residual[stopped] = (self.command - q - bias)[stopped]
            self.dragging[stopped] = False
            if np.any(np.abs(q - self.rest) > np.deg2rad(30)):
                raise RuntimeError("单次连续拖动超过 30°，已停止跟随")
            # 一阶跟随提供阻尼。其余轴固定参考姿态，补偿其他轴运动造成的重力变化。
            estimated = bias + self.residual
            error = q + estimated - self.command
            # 静摩擦和量化误差附近保留小死区，不追逐每个编码器计数。
            excess = np.sign(error) * np.maximum(np.abs(error) - self.deadband / 2, 0.0)
            # 若静差大于允许偏置，只允许向可实现的目标靠近，不能因限幅反向跟随。
            available = q + np.clip(estimated, -self.max_offset, self.max_offset) - self.command
            excess = np.clip(excess, np.minimum(available, 0), np.maximum(available, 0))
            follow = self.command + (1 - np.exp(-dt / 0.06)) * excess
            desired = np.where(self.dragging, follow, self.rest + estimated)

        step = self.velocity * dt
        self.command += np.clip(desired - self.command, -step, step)
        return self.command.copy()
