"""Stage 13 · 五轴位置环上的三维平移导纳，使用基座坐标系。"""

import numpy as np

from .admittance import Admittance3D
from .differential_ik import admittance_to_joint_velocity, damped_pseudoinverse

DEFAULT_MASS = 0.35
DEFAULT_DAMPING = 5.0
DEFAULT_DEADBAND = 0.16
DEFAULT_FOLLOW = 18.0
DEFAULT_J1_FOLLOW = 45.0
JOINT_DEADBAND = np.deg2rad(0.13)
DEFAULT_SPEED_MM_S = 120
MAX_SPEED_MM_S = 200
MAX_JOINT_DEG_S = 40
MAX_ACCEL_DEG_S2 = 120
DEFAULT_VELOCITY_GAIN = 0.2


class JointVelocityObserver:
    """变周期 α-β 位置观测器，速度回读只在同向且相近时修正估计。"""

    def __init__(self, q):
        self.position = q.copy()
        self.velocity = np.zeros(5)
        self.bus_velocity = np.zeros(5)

    def update(self, q, dt, measured=None):
        if not 0 < dt <= 0.1 or not np.isfinite(q).all():
            raise ValueError("速度观测周期或位置无效")
        pole = np.exp(-dt / 0.05)
        predicted = self.position + self.velocity * dt
        error = q - predicted
        self.position = predicted + (1 - pole**2) * error
        self.velocity += (1 - pole)**2 * error / dt
        if measured is not None:
            if np.shape(measured) != (5,) or not np.isfinite(measured).all():
                raise ValueError("速度反馈无效")
            # 零和非零读数都参与平滑，否则 0/50 跳变会系统性高估慢速。
            self.bus_velocity += (1 - pole) * (measured - self.bus_velocity)
            diff = self.bus_velocity - self.velocity
            valid = (self.bus_velocity * self.velocity > 0) & (np.abs(diff) <= np.deg2rad(5))
            self.velocity[valid] += 0.2 * (1 - pole) * diff[valid]
        return self.velocity.copy()


class ArmAdmittance:
    """准静态力估计。sent 始终为上一帧已读回的实际位置指令，单位 rad。"""

    def __init__(self, dynamics, q0, sent0, limits, joint_stiffness, mass=DEFAULT_MASS,
                 damping=DEFAULT_DAMPING, deadband=DEFAULT_DEADBAND,
                 follow=DEFAULT_FOLLOW, speed=DEFAULT_SPEED_MM_S / 1000,
                 j1_follow=DEFAULT_J1_FOLLOW, velocity_gain=DEFAULT_VELOCITY_GAIN,
                 j1_damping=False):
        self.dynamics = dynamics
        self.robot = dynamics.robot
        if not 0 <= velocity_gain <= 0.35:
            raise ValueError("速度辅助增益须在 0~0.35")
        self.velocity_gain = velocity_gain
        self.j1_damping = j1_damping
        self.k = np.asarray(joint_stiffness, dtype=float)
        if self.k.shape != (5,) or not np.isfinite(self.k).all() or np.any(self.k <= 0):
            raise ValueError("需要 5 个正的有限关节刚度 (N·m/rad)")
        if not (np.isfinite([mass, damping, deadband]).all()
                and mass > 0 and damping > 0 and 0 < deadband < 3):
            raise ValueError("质量和阻尼须为正，死区须在 (0, 3) N")
        if not 0 < speed <= MAX_SPEED_MM_S / 1000:
            raise ValueError(f"末端速度须在 (0, {MAX_SPEED_MM_S}] mm/s")
        if not 0 <= follow <= 20:
            raise ValueError("关节跟随增益须在 0~20 /s")
        if not 0 <= j1_follow <= 45:
            raise ValueError("J1 跟随增益须在 0~45 /s")
        self.follow = np.full(5, follow, dtype=float)
        self.deadbands = np.full(5, JOINT_DEADBAND)
        # 保持 --follow 0 全局关闭。J1 死区仍覆盖单个编码器计数 (360/4096°)。
        self.follow[0] = j1_follow if follow and not j1_damping else 0.0
        if self.follow[0] > 20:
            self.deadbands[0] = np.deg2rad(0.09)
        self.speed_limit = np.minimum(limits.velocity, np.deg2rad(MAX_JOINT_DEG_S))
        self.acceleration = np.minimum(limits.acceleration, np.deg2rad(MAX_ACCEL_DEG_S2))
        self.admittance = Admittance3D(
            mass=[mass]*3, damping=[damping]*3, stiffness=[0.0]*3,
            dt=0.02, x0=self.position(q0), force_deadband=deadband,
            force_filter_time=0.02, max_force=3.0, max_acceleration=0.20,
            max_velocity=speed, max_displacement=np.inf,
        )
        # 零刚度下显式阻尼项的积分步长需小于 2M/D。
        self.max_dt = min(0.02, 0.8 * mass / damping)
        if self.max_dt < 0.001:
            raise ValueError("阻尼与质量之比过大")
        self.reset(q0, sent0)

    def reset(self, q0, sent0):
        self.q0 = q0.copy()
        self.sent0 = sent0.copy()
        self.reference = q0.copy()
        self.g0 = self.dynamics.gravity_compensation_torque(q0)
        self.bias = self.g0 + self.k * (q0 - sent0)
        self.velocity = np.zeros(5)
        self.observer = JointVelocityObserver(q0)
        self.velocity_assist = np.zeros(5)
        self.command = sent0.copy()
        self.raw_force = np.zeros(3)
        self.deflection = np.zeros(5)
        self.pitch_hold = True
        self.pitch_settling = False
        self.pitch_rest = np.zeros(3)
        self.pitch_quiet = 0.0
        self.reference_speed = 0.0
        self.cartesian_limited = self.joint_limited = self.accel_limited = False
        self.admittance.reset(self.position(q0))

    def position(self, q):
        return self.robot.forward_kinematics(q)["position"]

    def estimate_force(self, q, sent):
        # 静平衡: K(q_sent - q) + JᵀF = g(q)。去掉启动时的静差与模型偏差。
        residual = self.dynamics.gravity_compensation_torque(q) + self.k * (q - sent) - self.bias
        jacobian = self.robot.compute_position_jacobian(q)
        if self.j1_damping:
            residual[0] = 0.0
            jacobian[:, 0] = 0.0
        self.deflection = residual / self.k
        self.force_map = damped_pseudoinverse(jacobian, damping=0.06).T
        force = self.force_map @ residual
        if not np.isfinite(force).all():
            raise ValueError("末端外力估计无效")
        self.raw_force = force
        return force

    def _update_pitch_hold(self, dt):
        # J2～J4 承受主要重力。短时允许轻推，持续小残差不再作为拖动输入。
        pitch = self.deflection[1:4]
        peak = np.max(np.abs(pitch))
        # 自然减速过程中，伺服滞后会改变静差。等参考停稳再记录重新起推的基线。
        if self.pitch_settling:
            if peak > np.deg2rad(0.6):
                self.pitch_settling = False
            else:
                self.pitch_rest = pitch.copy()
                if np.max(np.abs(self.velocity[1:4])) < np.deg2rad(0.1):
                    self.pitch_settling = False
                return
        if self.pitch_hold:
            if peak <= JOINT_DEADBAND or (
                    peak <= np.deg2rad(0.6)
                    and np.max(np.abs(pitch - self.pitch_rest)) <= JOINT_DEADBAND):
                return
            self.pitch_hold = False
        self.pitch_quiet = self.pitch_quiet + dt if peak <= np.deg2rad(0.4) else 0.0
        if self.pitch_quiet >= 0.24:
            self.pitch_hold = True
            self.pitch_settling = True
            self.pitch_rest = pitch.copy()
            self.pitch_quiet = 0.0

    def step(self, q, sent, dt, measured_velocity=None):
        if not 0 < dt <= 0.1:
            raise RuntimeError("导纳控制周期超时")
        model = self.admittance
        observed = self.observer.update(q, dt, measured_velocity)
        if self.j1_damping:
            self.reference[0] = self.command[0] = q[0]
        force = self.estimate_force(q, sent)
        self._update_pitch_hold(dt)
        if self.pitch_hold and np.any(self.deflection[1:4]):
            # 同时去除估力与关节辅助两条路径中的静差，保留原始读数供诊断。
            force = force - self.force_map[:, 1:4] @ (self.k[1:4] * self.deflection[1:4])
        # 零刚度没有回中项。每周期从实际可执行的参考出发，避免笛卡尔积分器
        # 落后于手推位移，随后把机械臂往旧目标拉回。
        origin = self.position(self.reference)
        model.x = origin.copy()
        steps = int(np.ceil(dt / self.max_dt))
        model.dt = dt / steps
        self.cartesian_limited = False
        for _ in range(steps):
            x, _, _, filtered = model.step(force)
            if np.linalg.norm(model.xd) >= model.max_velocity - 1e-12:
                self.cartesian_limited = True

        jacobian = self.robot.compute_position_jacobian(self.reference)
        if self.j1_damping:
            jacobian[:, 0] = 0.0
        dq = admittance_to_joint_velocity(
            jacobian=jacobian, desired_cartesian_velocity=(x - origin) / dt,
            cartesian_position_error=np.zeros(3),
            q=self.reference, q_reference=self.q0, nullspace_gain=0.0, damping=0.035,
            max_joint_velocity=self.speed_limit,
        )
        # 补足仅用 XYZ 估力时衰减的关节运动（尤其是腕部转动）。
        # 静差已在 reset 中扣除，忽略单个编码器计数的微小波动。
        excess = np.maximum(np.abs(self.deflection) - self.deadbands, 0.0)
        local = self.follow * np.sign(self.deflection) * excess
        # 只加强底座死区外前 0.2° 的跟随，长周期不让辅助单帧追过偏差。
        fine = min(excess[0], np.deg2rad(0.2))
        base_rate = min(self.follow[0], 30.0)
        j1_speed = self.follow[0] * fine + base_rate * (excess[0] - fine)
        local[0] = np.sign(self.deflection[0]) * min(j1_speed, 0.9 * excess[0] / dt)
        if self.pitch_hold:
            local[1:4] = 0.0
        # 仅在补偿后偏转和观测运动同向时助推，速度不能单独启动或维持运动。
        aligned = np.maximum(np.sign(local) * observed, 0.0)
        self.velocity_assist = np.sign(local) * np.minimum(
            self.velocity_gain * aligned, 0.5 * np.abs(local))
        local += self.velocity_assist
        self.joint_limited = bool(np.any(np.abs(dq) >= self.speed_limit)
                                  or np.any(np.abs(dq + local) > self.speed_limit))
        dq = np.clip(dq + local, -self.speed_limit, self.speed_limit)
        # 先把合成速度投影到可执行范围，避免每帧向不可达速度加速后又被截断。
        requested_speed = np.linalg.norm(jacobian @ dq)
        if requested_speed > model.max_velocity:
            self.cartesian_limited = True
            dq *= model.max_velocity / requested_speed
        change = self.acceleration * dt
        self.accel_limited = bool(np.any(np.abs(dq - self.velocity) > change))
        self.velocity += np.clip(dq - self.velocity, -change, change)
        # 姿态变化及各轴不同的加速度可能使过渡速度再次超限。
        speed = np.linalg.norm(jacobian @ self.velocity)
        if speed > model.max_velocity:
            self.cartesian_limited = True
            self.velocity *= model.max_velocity / speed
        self.reference_speed = min(speed, model.max_velocity)
        self.reference = self.reference + self.velocity * dt
        model.x = self.position(self.reference)

        # 起点已有保持偏置，仅补偿相对起点变化的重力，避免启动跳变。
        dg = self.dynamics.gravity_compensation_torque(self.reference) - self.g0
        offset = np.clip(dg / self.k, -np.deg2rad(2), np.deg2rad(2))
        target = self.sent0 + (self.reference - self.q0) + offset
        if self.j1_damping:
            target[0] = q[0]
        if np.any(np.abs(target - self.command) > self.speed_limit * dt):
            self.joint_limited = True
        self.command += np.clip(target - self.command, -self.speed_limit * dt, self.speed_limit * dt)
        return self.command.copy(), filtered
