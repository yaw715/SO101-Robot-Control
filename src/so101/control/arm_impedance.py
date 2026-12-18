"""Stage 14 · 用位置伺服的等效刚度近似实现 Stage 8 的末端阻抗。"""

import numpy as np

from .arm_admittance import JointVelocityObserver
from .impedance import CartesianImpedance3D
from .torque_control import compute_impedance_torque


class JointReturn:
    """借鉴 huowangque/so101-impedance-control 的推回分离思路，按位置伺服重新设计。

    https://github.com/huowangque/so101-impedance-control/blob/main/docs/control.md
    """

    def __init__(self):
        self.peak = 0.0
        self.trim = np.zeros(3)
        self.k = np.array([2.7, 3.5, 3.5, 1.8, 0.8])
        self.d = np.array([0.24, 0.30, 0.23, 0.12, 0.08])

    def torque(self, delta, velocity, displacement, jacobian):
        # 各轴独立判断推开方向。越过中心时用连续函数过渡，不按停滞时间切换。
        outward = np.tanh(delta / np.deg2rad(0.5)) * velocity
        relief = np.tanh(np.maximum(outward, 0) / 0.04)
        relief /= 1 + (velocity / 0.4)**4
        # 肩部大偏转时逐步恢复刚度。重力补偿在外部单独计算。
        relief[1] /= 1 + (delta[1] / np.deg2rad(12))**2
        spring = self.k * delta * (1 - 0.55 * relief)
        inward = np.tanh(np.maximum(-outward, 0) / 0.06)
        middle = np.tanh(delta / np.deg2rad(3))**2
        damping = self.d * velocity * (1 - 0.4 * inward * middle)

        # 锁定同一平衡点。只有末端从峰值回撤后才引入有限的 XYZ 修正。
        r = np.linalg.norm(displacement)
        radial = displacement @ (jacobian @ velocity) / max(r, 1e-6)
        if radial > 0.005 or r < 0.0008:
            self.peak = r
        self.peak = max(self.peak, r)
        back = np.clip((self.peak - r - 0.001) / 0.004, 0, 1)
        window = np.clip((0.030 - r) / 0.015, 0, 1) * np.clip((r - 0.0008) / 0.003, 0, 1)
        gain = back * window / (1 + (radial / 0.025)**2)
        self.trim = -0.20 * gain * displacement / max(r, 0.002)
        return -spring - damping + jacobian.T @ self.trim


class ArmImpedance:
    def __init__(self, dynamics, q0, sent0, limits, stiffness=(40, 40, 50),
                 damping=(8, 8, 10), servo_stiffness=(16,) * 5, profile="xyz"):
        if profile not in ("xyz", "joint"):
            raise ValueError("未知阻抗模式")
        self.profile = profile
        self.dynamics = dynamics
        self.robot = dynamics.robot
        self.k = np.asarray(servo_stiffness, dtype=float)
        for name, values, size in (("末端刚度", stiffness, 3), ("阻尼", damping, 3),
                                   ("舵机刚度", self.k, 5)):
            a = np.asarray(values, dtype=float)
            if a.shape != (size,) or not np.isfinite(a).all() or np.any(a <= 0):
                raise ValueError(f"{name}需要 {size} 个有限正数")
        self.impedance = CartesianImpedance3D(stiffness, damping, max_force=3.0)
        self.speed = np.minimum(limits.velocity, np.deg2rad(20))
        self.acceleration = np.minimum(limits.acceleration, np.deg2rad(80))
        self.reset(q0, sent0)

    def reset(self, q, sent):
        self.joint = JointReturn() if self.profile == "joint" else None
        self.q0 = q.copy()
        self.x0 = self.robot.forward_kinematics(q)["position"].copy()
        self.g0 = self.dynamics.gravity_compensation_torque(q).copy()
        self.hold = sent - q
        self.observer = JointVelocityObserver(q)
        self.command = sent.copy()
        self.velocity = np.zeros(5)
        self.z_extreme = 0.0
        self.z_direction = 0
        self.elapsed = 0.0
        self.reversals = []

    def _check_vertical_motion(self, z, dt):
        # 以局部极值为基准，识别偏离平衡点的振荡。忽略小于 2 mm 的回摆。
        self.elapsed += dt
        delta = z - self.z_extreme
        if self.z_direction * delta > 0:
            self.z_extreme = z
        elif abs(delta) >= 0.002:
            if self.z_direction:
                self.reversals = [t for t in self.reversals if self.elapsed - t <= 2.0]
                self.reversals.append(self.elapsed)
                if len(self.reversals) >= 4:
                    raise RuntimeError("末端上下反复换向，停止更新目标。舵机仍保持最后指令，请托稳机械臂")
            self.z_direction = np.sign(delta)
            self.z_extreme = z

    def step(self, q, dt, measured_velocity=None):
        if not 0 < dt <= 0.1:
            raise RuntimeError("阻抗控制周期超时")
        qd = self.observer.update(q, dt, measured_velocity)
        x = self.robot.forward_kinematics(q)["position"]
        self.displacement = x - self.x0
        self._check_vertical_motion(self.displacement[2], dt)
        j = self.robot.compute_position_jacobian(q)
        # 启动时的位置指令已经包含静态保持力，仅追加重力变化量。
        gravity = self.dynamics.gravity_compensation_torque(q) - self.g0
        if self.joint is not None:
            self.joint_torque = self.joint.torque(q - self.q0, qd, self.displacement, j)
            torque = gravity + self.joint_torque
        else:
            self.force = self.impedance.compute_force(x, j @ qd, self.x0)
            torque, _, _ = compute_impedance_torque(
                jacobian=j, cartesian_force=self.force, bias_torque=gravity,
                q=q, qd=qd, q_reference=self.q0,
                nullspace_stiffness=[0.3, 0.3, 0.2, 0.1, 0.05],
                nullspace_damping=[0.05, 0.05, 0.04, 0.02, 0.01], dls_damping=0.03,
            )
        if not np.isfinite(torque).all():
            raise ValueError("阻抗力矩无效")
        # K_servo (q_cmd - q) ≈ tau。每帧从实测角计算，避免积分静差。
        offset = np.clip(torque / self.k, -np.deg2rad(2), np.deg2rad(2))
        error = q + self.hold + offset - self.command
        # 位置环平滑跟随，按剩余距离提前减速。
        limit = np.minimum(self.speed, np.sqrt(2 * self.acceleration * np.abs(error)))
        desired = np.clip(error * (-np.expm1(-dt / 0.05) / dt), -limit, limit)
        change = self.acceleration * dt
        self.velocity += np.clip(desired - self.velocity, -change, change)
        self.command += self.velocity * dt
        return self.command.copy()
