
import numpy as np


class Admittance3D:
    """
    三维笛卡尔空间离散导纳控制器。

    输入：
        外部作用力 F_ext，单位 N。

    输出：
        期望末端位置 x，单位 m。
        期望末端速度 xd，单位 m/s。

    控制模型：

        M * xdd + D * xd + K * (x - x0) = F_ext

    数值积分：
        半隐式欧拉法。
    """

    def __init__(
        self,
        mass,
        damping,
        stiffness,
        dt,
        x0,
        force_deadband=0.15,
        force_filter_time=0.03,
        max_force=3.0,
        max_acceleration=0.5,
        max_velocity=0.04,
        max_displacement=0.08,
    ):

        # ==========================================
        # 1. 基本参数
        # ==========================================

        self.dt = float(dt)

        if self.dt <= 0:
            raise ValueError("dt must be positive")

        self.M = self._to_matrix(mass)

        self.D = self._to_matrix(damping)

        self.K = self._to_matrix(stiffness)

        # 虚拟质量必须正定
        if np.min(np.linalg.eigvalsh(self.M)) <= 0:
            raise ValueError("Mass matrix must be positive definite")

        # 阻尼和刚度矩阵至少应该半正定
        if np.min(np.linalg.eigvalsh(self.D)) < -1e-10:
            raise ValueError("Damping matrix must be positive semidefinite")

        if np.min(np.linalg.eigvalsh(self.K)) < -1e-10:
            raise ValueError("Stiffness matrix must be positive semidefinite")

        # ==========================================
        # 2. 输入限制参数
        # ==========================================

        self.force_deadband = float(force_deadband)

        self.force_filter_time = float(force_filter_time)

        self.max_force = float(max_force)

        self.max_acceleration = float(max_acceleration)

        self.max_velocity = float(max_velocity)

        self.max_displacement = float(max_displacement)

        # ==========================================
        # 3. 状态初始化
        # ==========================================

        self.reset(x0)

    @staticmethod
    def _to_matrix(value):
        """
        将三维向量转换为 3x3 对角矩阵。

        同时允许直接传入 3x3 矩阵。
        """

        value = np.asarray(
            value,
            dtype=float
        )

        if value.shape == (3,):

            return np.diag(value)

        if value.shape == (3, 3):

            return value.copy()

        raise ValueError(
            "Parameter must have shape (3,) or (3, 3)"
        )

    @staticmethod
    def _clip_norm(vector, max_norm):
        """
        限制向量的欧几里得范数。
        """

        norm = np.linalg.norm(vector)

        if norm > max_norm:

            return vector * (max_norm / norm)

        return vector

    def reset(self, x0):
        """
        重置导纳控制器状态。

        x0:
            初始参考位置，单位 m。
        """

        self.x0 = np.asarray(
            x0,
            dtype=float
        ).reshape(3).copy()

        self.x = self.x0.copy()

        self.xd = np.zeros(3)

        self.xdd = np.zeros(3)

        self.force_filtered = np.zeros(3)

    def _process_force(self, force):
        """
        外力预处理：

        1. 限幅
        2. 死区处理
        3. 一阶低通滤波
        """

        force = np.asarray(
            force,
            dtype=float
        ).reshape(3)

        # 1. 力幅值限制
        force = self._clip_norm(
            force,
            self.max_force
        )

        # 2. 死区
        force_norm = np.linalg.norm(force)

        if force_norm <= self.force_deadband:

            force = np.zeros(3)

        else:

            force = (
                force
                * (force_norm - self.force_deadband)
                / force_norm
            )

        # 3. 一阶低通滤波
        if self.force_filter_time <= 0:

            alpha = 1.0

        else:

            alpha = (
                self.dt
                / (self.force_filter_time + self.dt)
            )

        self.force_filtered += (
            alpha
            * (force - self.force_filtered)
        )

        return self.force_filtered.copy()

    def step(self, force):
        """
        执行一次导纳控制更新。

        参数：
            force:
                三维外力，单位 N。

        返回：
            x:
                期望末端位置。

            xd:
                期望末端速度。

            xdd:
                期望末端加速度。

            force_filtered:
                处理后的外力。
        """

        # ==========================================
        # 1. 外力预处理
        # ==========================================

        force = self._process_force(
            force
        )

        # ==========================================
        # 2. 计算虚拟加速度
        # ==========================================

        displacement = (
            self.x - self.x0
        )

        rhs = (
            force
            - self.D @ self.xd
            - self.K @ displacement
        )

        self.xdd = np.linalg.solve(
            self.M,
            rhs
        )

        # 加速度限幅
        self.xdd = self._clip_norm(
            self.xdd,
            self.max_acceleration
        )

        # ==========================================
        # 3. 半隐式欧拉：更新速度
        # ==========================================

        self.xd = (
            self.xd
            + self.xdd * self.dt
        )

        self.xd = self._clip_norm(
            self.xd,
            self.max_velocity
        )

        # ==========================================
        # 4. 更新位置
        # ==========================================

        self.x = (
            self.x
            + self.xd * self.dt
        )

        # ==========================================
        # 5. 位移限制
        # ==========================================

        displacement = (
            self.x - self.x0
        )

        distance = np.linalg.norm(
            displacement
        )

        if distance > self.max_displacement:

            direction = (
                displacement / distance
            )

            self.x = (
                self.x0
                + direction * self.max_displacement
            )

            # 消除继续向边界外运动的径向速度
            outward_speed = np.dot(
                self.xd,
                direction
            )

            if outward_speed > 0:

                self.xd -= (
                    outward_speed * direction
                )

        return (
            self.x.copy(),
            self.xd.copy(),
            self.xdd.copy(),
            self.force_filtered.copy()
        )
