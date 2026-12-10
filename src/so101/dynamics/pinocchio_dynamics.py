
import numpy as np
import pinocchio as pin


class SO101Dynamics:
    """
    SO-101 机器人动力学计算模块。

    负责计算：

        1. Mass Matrix
        2. Gravity
        3. Nonlinear Effects
        4. Inverse Dynamics

    注意：

        本模块只计算动力学量，
        不直接控制机械臂。
    """

    def __init__(
        self,
        robot,
        gripper_position=0.0
    ):

        self.robot = robot

        self.model = robot.model

        self.data = robot.data

        self.arm_q_indices = np.asarray(
            robot.arm_q_indices,
            dtype=int
        )

        self.arm_v_indices = np.asarray(
            robot.arm_v_indices,
            dtype=int
        )

        self.gripper_q_index = getattr(
            robot,
            "gripper_q_index",
            None
        )

        self.gripper_position = (
            gripper_position
        )

        self.dof = len(
            self.arm_q_indices
        )

    # ==================================================
    # 1. 输入检查
    # ==================================================

    def _validate_vector(
        self,
        value,
        name
    ):

        value = np.asarray(
            value,
            dtype=float
        )

        if value.shape != (self.dof,):

            raise ValueError(
                f"{name} must have shape ({self.dof},)"
            )

        if not np.all(
            np.isfinite(value)
        ):

            raise ValueError(
                f"{name} contains NaN or Inf"
            )

        return value

    # ==================================================
    # 2. 构造 Pinocchio 完整配置
    # ==================================================

    def _build_full_configuration(
        self,
        q
    ):

        q = self._validate_vector(
            q,
            "q"
        )

        q_full = pin.neutral(
            self.model
        )

        # 设置五个机械臂关节
        q_full[self.arm_q_indices] = q

        # 固定夹爪位置
        if self.gripper_q_index is not None:

            q_full[
                self.gripper_q_index
            ] = self.gripper_position

        return q_full

    # ==================================================
    # 3. 构造完整速度
    # ==================================================

    def _build_full_velocity(
        self,
        qd
    ):

        qd = self._validate_vector(
            qd,
            "qd"
        )

        qd_full = np.zeros(
            self.model.nv
        )

        qd_full[
            self.arm_v_indices
        ] = qd

        return qd_full

    # ==================================================
    # 4. 构造完整加速度
    # ==================================================

    def _build_full_acceleration(
        self,
        qdd
    ):

        qdd = self._validate_vector(
            qdd,
            "qdd"
        )

        qdd_full = np.zeros(
            self.model.nv
        )

        qdd_full[
            self.arm_v_indices
        ] = qdd

        return qdd_full

    # ==================================================
    # 5. 质量矩阵
    # ==================================================

    def mass_matrix(
        self,
        q
    ):

        q_full = self._build_full_configuration(
            q
        )

        pin.crba(
            self.model,
            self.data,
            q_full
        )

        M_full = self.data.M.copy()

        # CRBA 结果对称化
        M_full = (
            np.triu(M_full)
            + np.triu(M_full, 1).T
        )

        # 提取五个机械臂关节
        M_arm = M_full[
            np.ix_(
                self.arm_v_indices,
                self.arm_v_indices
            )
        ]

        return M_arm

    # ==================================================
    # 6. 重力广义力
    # ==================================================

    def gravity(
        self,
        q
    ):

        q_full = self._build_full_configuration(
            q
        )

        gravity_full = (
            pin.computeGeneralizedGravity(

                self.model,

                self.data,

                q_full

            )
        )

        return gravity_full[
            self.arm_v_indices
        ].copy()

    # ==================================================
    # 7. 非线性动力学项
    # ==================================================

    def nonlinear_effects(
        self,
        q,
        qd
    ):

        q_full = self._build_full_configuration(
            q
        )

        qd_full = self._build_full_velocity(
            qd
        )

        nle_full = pin.nonLinearEffects(

            self.model,

            self.data,

            q_full,

            qd_full

        )

        return nle_full[
            self.arm_v_indices
        ].copy()

    # ==================================================
    # 8. 逆动力学
    # ==================================================

    def inverse_dynamics(
        self,
        q,
        qd,
        qdd
    ):

        q_full = self._build_full_configuration(
            q
        )

        qd_full = self._build_full_velocity(
            qd
        )

        qdd_full = self._build_full_acceleration(
            qdd
        )

        tau_full = pin.rnea(

            self.model,

            self.data,

            q_full,

            qd_full,

            qdd_full

        )

        return tau_full[
            self.arm_v_indices
        ].copy()
