import numpy as np


class CartesianImpedance3D:
    """
    三维笛卡尔空间阻抗控制器。

    控制模型：

        F_cmd = K * (x_ref - x)
                + D * (xd_ref - xd)

    输入：
        当前末端位置 x
        当前末端速度 xd
        参考末端位置 x_ref

    输出：
        期望笛卡尔控制力 F_cmd

    注意：
        本控制器不直接输出关节力矩。
        关节力矩映射由 torque_control.py 完成。
    """

    def __init__(
        self,
        stiffness,
        damping,
        max_force=5.0,
    ):

        self.K = self._to_matrix(
            stiffness
        )

        self.D = self._to_matrix(
            damping
        )

        self.max_force = float(
            max_force
        )

        if self.max_force <= 0:
            raise ValueError(
                "max_force must be positive"
            )

        # 刚度矩阵必须正定
        if np.min(
            np.linalg.eigvalsh(self.K)
        ) <= 0:

            raise ValueError(
                "Stiffness matrix must be positive definite"
            )

        # 阻尼矩阵必须半正定
        if np.min(
            np.linalg.eigvalsh(self.D)
        ) < -1e-10:

            raise ValueError(
                "Damping matrix must be positive semidefinite"
            )

    @staticmethod
    def _to_matrix(value):

        value = np.asarray(
            value,
            dtype=float
        )

        if value.shape == (3,):

            return np.diag(value)

        if value.shape == (3, 3):

            return value.copy()

        raise ValueError(
            "Expected a 3D vector or 3x3 matrix"
        )

    @staticmethod
    def _clip_norm(vector, max_norm):

        norm = np.linalg.norm(
            vector
        )

        if norm > max_norm:

            return (
                vector
                * max_norm
                / norm
            )

        return vector

    def compute_force(
        self,
        x,
        xd,
        x_ref,
        xd_ref=None,
    ):
        """
        计算笛卡尔空间阻抗控制力。

        参数：
            x:
                当前末端位置。

            xd:
                当前末端速度。

            x_ref:
                参考末端位置。

            xd_ref:
                参考末端速度，默认零。

        返回：
            F_cmd:
                期望笛卡尔控制力。
        """

        x = np.asarray(
            x,
            dtype=float
        ).reshape(3)

        xd = np.asarray(
            xd,
            dtype=float
        ).reshape(3)

        x_ref = np.asarray(
            x_ref,
            dtype=float
        ).reshape(3)

        if xd_ref is None:

            xd_ref = np.zeros(3)

        else:

            xd_ref = np.asarray(
                xd_ref,
                dtype=float
            ).reshape(3)

        # ======================================
        # 1. 位置误差
        # ======================================

        position_error = (
            x - x_ref
        )

        # ======================================
        # 2. 速度误差
        # ======================================

        velocity_error = (
            xd - xd_ref
        )

        # ======================================
        # 3. 计算弹簧力和阻尼力
        # ======================================

        spring_force = (
            -self.K @ position_error
        )

        damping_force = (
            -self.D @ velocity_error
        )

        # ======================================
        # 4. 合成控制力
        # ======================================

        force = (
            spring_force
            + damping_force
        )

        # ======================================
        # 5. 力幅值限制
        # ======================================

        force = self._clip_norm(
            force,
            self.max_force
        )

        return force