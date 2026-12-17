
from pathlib import Path

import numpy as np
import pinocchio as pin


class SO101PinocchioModel:
    """
    SO-101 机器人模型封装。

    负责：
        1. 加载 URDF
        2. 管理 Pinocchio Model / Data
        3. 管理五个机械臂关节
        4. 正运动学
        5. 雅可比矩阵
        6. 数值逆运动学

    单位约定：
        角度：rad
        位置：m
        速度：rad/s
    """

    # 五个机械臂关节
    ARM_JOINT_NAMES = [
        "shoulder_pan",
        "shoulder_lift",
        "elbow_flex",
        "wrist_flex",
        "wrist_roll",
    ]

    # 夹爪关节
    GRIPPER_JOINT_NAME = "gripper"

    # 末端 Frame
    END_EFFECTOR_FRAME = "gripper_frame_link"

    ARM_DOF = 5

    def __init__(self, urdf_path):

        # ==========================================
        # 1. 加载 URDF
        # ==========================================

        self.urdf_path = Path(urdf_path)

        if not self.urdf_path.exists():
            raise FileNotFoundError(
                f"URDF not found: {self.urdf_path}"
            )

        self.model = pin.buildModelFromUrdf(
            str(self.urdf_path)
        )

        self.data = self.model.createData()

        # ==========================================
        # 2. 建立五个机械臂关节映射
        # ==========================================

        self.arm_joint_ids = []

        self.arm_q_indices = []

        self.arm_v_indices = []

        for joint_name in self.ARM_JOINT_NAMES:

            joint_id = self.model.getJointId(
                joint_name
            )

            if joint_id == 0:
                raise ValueError(
                    f"Joint not found: {joint_name}"
                )

            joint = self.model.joints[joint_id]

            # 本项目五个关节均为单自由度旋转关节
            if joint.nq != 1 or joint.nv != 1:
                raise ValueError(
                    f"Unexpected joint dimension: {joint_name}"
                )

            self.arm_joint_ids.append(joint_id)

            self.arm_q_indices.append(
                joint.idx_q
            )

            self.arm_v_indices.append(
                joint.idx_v
            )

        self.arm_q_indices = np.array(
            self.arm_q_indices,
            dtype=int
        )

        self.arm_v_indices = np.array(
            self.arm_v_indices,
            dtype=int
        )

        # ==========================================
        # 3. 建立夹爪关节映射
        # ==========================================

        gripper_id = self.model.getJointId(
            self.GRIPPER_JOINT_NAME
        )

        if gripper_id == 0:
            raise ValueError(
                "Gripper joint not found"
            )

        gripper_joint = self.model.joints[
            gripper_id
        ]

        self.gripper_q_index = gripper_joint.idx_q

        self.gripper_v_index = gripper_joint.idx_v

        self.gripper_lower_limit = (
            self.model.lowerPositionLimit[
                self.gripper_q_index
            ]
        )

        self.gripper_upper_limit = (
            self.model.upperPositionLimit[
                self.gripper_q_index
            ]
        )

        # ==========================================
        # 4. 获取末端 Frame
        # ==========================================

        self.frame_id = self.model.getFrameId(
            self.END_EFFECTOR_FRAME
        )

        if self.frame_id >= len(self.model.frames):
            raise ValueError(
                "End-effector frame not found"
            )

        # ==========================================
        # 5. 获取五个关节的限位
        # ==========================================

        self.lower_limits = np.array([
            self.model.lowerPositionLimit[idx]
            for idx in self.arm_q_indices
        ])

        self.upper_limits = np.array([
            self.model.upperPositionLimit[idx]
            for idx in self.arm_q_indices
        ])

    # ==================================================
    # A. 打印模型信息
    # ==================================================

    def print_model_info(self):

        print("========== SO-101 Model ==========")

        print("URDF:", self.urdf_path)

        print("nq:", self.model.nq)

        print("nv:", self.model.nv)

        print("njoints:", self.model.njoints)

        print("\nArm joint mapping:")

        for i, name in enumerate(
            self.ARM_JOINT_NAMES
        ):

            print(
                f"{name:20s} "
                f"joint_id={self.arm_joint_ids[i]} "
                f"idx_q={self.arm_q_indices[i]} "
                f"idx_v={self.arm_v_indices[i]}"
            )

        print("\nJoint lower limits (rad):")

        print(self.lower_limits)

        print("\nJoint upper limits (rad):")

        print(self.upper_limits)

        print("\nEnd-effector frame ID:")

        print(self.frame_id)

    # ==================================================
    # B. 检查五关节配置
    # ==================================================

    def _validate_arm_configuration(self, q_arm):

        q_arm = np.asarray(
            q_arm,
            dtype=float
        )

        if q_arm.shape != (self.ARM_DOF,):
            raise ValueError(
                "q_arm must contain exactly 5 values"
            )

        if not np.all(np.isfinite(q_arm)):
            raise ValueError(
                "Joint configuration contains invalid values"
            )

        return q_arm

    # ==================================================
    # C. 构造完整机器人配置
    # ==================================================

    def make_configuration(
        self,
        q_arm,
        gripper_position=0.0
    ):
        """
        输入五个机械臂关节角度，
        生成包含夹爪的完整 Pinocchio 配置。
        """

        q_arm = self._validate_arm_configuration(
            q_arm
        )

        gripper_position = float(
            gripper_position
        )

        if not np.isfinite(gripper_position):
            raise ValueError(
                "Invalid gripper position"
            )

        if not (
            self.gripper_lower_limit
            <= gripper_position
            <= self.gripper_upper_limit
        ):
            raise ValueError(
                "Gripper position exceeds joint limits"
            )

        # 获取完整机器人中性配置
        q = pin.neutral(self.model)

        # 按照关节索引写入五个关节角度
        q[self.arm_q_indices] = q_arm

        # 写入夹爪角度
        q[self.gripper_q_index] = gripper_position

        return q

    # ==================================================
    # D. 正运动学
    # ==================================================

    def forward_kinematics(
        self,
        q_arm,
        gripper_position=0.0
    ):
        """
        输入：
            q_arm: 五个关节角度，rad

        输出：
            position: 末端位置，m
            rotation: 末端旋转矩阵
            homogeneous: 末端齐次变换矩阵
        """

        q = self.make_configuration(
            q_arm,
            gripper_position
        )

        # 计算关节空间位置
        pin.forwardKinematics(
            self.model,
            self.data,
            q
        )

        # 更新 Frame 位姿
        pin.updateFramePlacements(
            self.model,
            self.data
        )

        # 获取末端 SE3
        pose = self.data.oMf[self.frame_id]

        position = pose.translation.copy()

        rotation = pose.rotation.copy()

        # 构造齐次变换矩阵
        T = np.eye(4)

        T[:3, :3] = rotation

        T[:3, 3] = position

        return {
            "position": position,
            "rotation": rotation,
            "homogeneous": T,
        }

    # ==================================================
    # E. 获取任意 Frame 位姿
    # ==================================================

    def get_frame_pose(
        self,
        q_arm,
        frame_name,
        gripper_position=0.0
    ):

        frame_id = self.model.getFrameId(
            frame_name
        )

        if frame_id >= len(self.model.frames):
            raise ValueError(
                f"Frame not found: {frame_name}"
            )

        q = self.make_configuration(
            q_arm,
            gripper_position
        )

        pin.forwardKinematics(
            self.model,
            self.data,
            q
        )

        pin.updateFramePlacements(
            self.model,
            self.data
        )

        pose = self.data.oMf[frame_id]

        return {
            "position": pose.translation.copy(),
            "rotation": pose.rotation.copy(),
        }

    # ==================================================
    # F. 计算雅可比矩阵
    # ==================================================

    def compute_jacobian(
        self,
        q_arm,
        reference_frame=pin.ReferenceFrame.LOCAL_WORLD_ALIGNED,
        gripper_position=0.0
    ):
        """
        返回五个机械臂关节对应的 6x5 雅可比矩阵。

        前三行：线速度雅可比
        后三行：角速度雅可比
        """

        q = self.make_configuration(
            q_arm,
            gripper_position
        )

        J_full = pin.computeFrameJacobian(
            self.model,
            self.data,
            q,
            self.frame_id,
            reference_frame
        )

        # 通过 idx_v 提取五个机械臂关节
        J = J_full[:, self.arm_v_indices]

        return J.copy()

    # ==================================================
    # G. 计算位置雅可比
    # ==================================================

    def compute_position_jacobian(
        self,
        q_arm
    ):

        J = self.compute_jacobian(
            q_arm,
            pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
        )

        return J[:3, :]

    # ==================================================
    # H. 配置空间积分
    # ==================================================

    def integrate_arm_configuration(
        self,
        q_arm,
        delta_q
    ):
        """
        使用 Pinocchio 的 integrate 更新配置。

        delta_q 表示关节配置增量，单位 rad。
        """

        q_arm = self._validate_arm_configuration(
            q_arm
        )

        delta_q = self._validate_arm_configuration(
            delta_q
        )

        # 生成完整机器人配置
        q_full = self.make_configuration(
            q_arm
        )

        # 创建完整切空间增量
        v_full = np.zeros(
            self.model.nv
        )

        v_full[self.arm_v_indices] = delta_q

        # 配置空间积分
        q_next = pin.integrate(
            self.model,
            q_full,
            v_full
        )

        return q_next[
            self.arm_q_indices
        ].copy()

    # ==================================================
    # I. 获取关节限位
    # ==================================================

    def get_joint_limits(self):

        return (
            self.lower_limits.copy(),
            self.upper_limits.copy()
        )

    # ==================================================
    # J. 数值逆运动学：DLS
    # ==================================================

    def inverse_kinematics_position(
        self,
        target_position,
        q_init,
        max_iterations=200,
        tolerance=1e-4,
        damping=0.02,
        max_joint_step=0.15
    ):
        """
        基于阻尼最小二乘法的 XYZ 位置逆运动学。

        输入：
            target_position: 目标 XYZ，单位 m
            q_init: 初始五关节配置，单位 rad

        输出：
            success: 是否收敛
            q: 计算得到的关节配置
            position: 最终末端位置
            error: 最终位置误差，单位 m
            iterations: 迭代次数
        """

        target_position = np.asarray(
            target_position,
            dtype=float
        )

        if target_position.shape != (3,):
            raise ValueError(
                "target_position must have 3 values"
            )

        if not np.all(np.isfinite(target_position)):
            raise ValueError(
                "Target position contains invalid values"
            )

        q = self._validate_arm_configuration(
            q_init
        ).copy()

        if max_iterations <= 0:
            raise ValueError(
                "max_iterations must be positive"
            )

        if damping <= 0 or max_joint_step <= 0:
            raise ValueError(
                "damping and max_joint_step must be positive"
            )

        # 限制初始关节配置
        q = np.clip(
            q,
            self.lower_limits,
            self.upper_limits
        )

        current_damping = float(damping)

        success = False

        iteration = 0

        # ==========================================
        # 迭代求解
        # ==========================================

        for iteration in range(
            1,
            max_iterations + 1
        ):

            # 1. 当前末端位置
            current_position = (
                self.forward_kinematics(q)["position"]
            )

            # 2. 计算位置误差
            error = (
                target_position - current_position
            )

            error_norm = np.linalg.norm(error)

            # 3. 判断是否收敛
            if error_norm < tolerance:

                success = True

                break

            # 4. 计算位置雅可比
            J = self.compute_position_jacobian(q)

            # 5. 阻尼最小二乘
            A = (
                J @ J.T
                + current_damping**2
                * np.eye(3)
            )

            dq = J.T @ np.linalg.solve(
                A,
                error
            )

            # 接近限位时逐渐降低向外运动的权重，让其余关节承担位移。
            # 重分配后其他轴可能反向，逐轴更新权重，下一次 IK 迭代重新判断。
            weights = np.ones_like(q)
            for _ in range(len(q)):
                margin = np.where(dq > 0, self.upper_limits - q, q - self.lower_limits)
                available = np.clip(margin / np.deg2rad(10), 0.0, 1.0)
                if np.all(available >= weights):
                    break
                weights = np.minimum(weights, available)
                weighted_jt = weights[:, None] ** 2 * J.T
                dq = weighted_jt @ np.linalg.solve(
                    J @ weighted_jt + current_damping**2 * np.eye(3), error
                )

            # 6. 限制单次关节增量
            dq_norm = np.linalg.norm(dq)

            if dq_norm > max_joint_step:

                dq = (
                    dq
                    * max_joint_step
                    / dq_norm
                )

            # 7. 简单回溯线搜索
            accepted = False

            for alpha in [1.0, 0.5, 0.25, 0.125]:

                q_candidate = (
                    self.integrate_arm_configuration(
                        q,
                        alpha * dq
                    )
                )

                # 关节限位保护
                q_candidate = np.clip(
                    q_candidate,
                    self.lower_limits,
                    self.upper_limits
                )

                candidate_position = (
                    self.forward_kinematics(
                        q_candidate
                    )["position"]
                )

                candidate_error = np.linalg.norm(
                    target_position - candidate_position
                )

                # 只接受能减小误差的更新
                if candidate_error < error_norm:

                    q = q_candidate

                    accepted = True

                    break

            if not accepted:

                # 如果更新无效，增加阻尼
                current_damping *= 2.0

                if current_damping > 1.0:
                    break

            else:

                # 如果更新有效，逐步减小阻尼
                current_damping = max(
                    current_damping * 0.9,
                    1e-4
                )

        # ==========================================
        # 返回最终结果
        # ==========================================

        final_position = (
            self.forward_kinematics(q)["position"]
        )

        final_error = np.linalg.norm(
            target_position - final_position
        )

        success = final_error < tolerance

        return {
            "success": success,
            "q": q.copy(),
            "position": final_position.copy(),
            "error": float(final_error),
            "iterations": iteration,
        }

    # ==================================================
    # Full Pose Inverse Kinematics
    # ==================================================

    def inverse_kinematics_pose(
        self,
        target_position,
        target_rotation,
        q_init,
        gripper_position=0.0,
        max_iterations=300,
        position_tolerance=1e-4,
        orientation_tolerance=1e-3,
        damping=0.02,
        max_joint_step=0.10,
        orientation_length_scale=0.05,
        refinement_steps=0,
    ):
        """
        完整位姿逆运动学。

        同时约束：
            1. 末端 XYZ 位置
            2. 末端三维姿态

        注意：
            SO-101 本体只有 5 个自由度，
            目标位姿有 6 个约束。

            因此不保证任意目标位姿都能够求解成功。

        参数：
            target_position:
                目标 XYZ 位置，单位 m。

            target_rotation:
                目标 3x3 旋转矩阵。

            q_init:
                初始五关节角度，单位 rad。

            gripper_position:
                夹爪位置，默认固定为 0。

            max_iterations:
                最大迭代次数。

            position_tolerance:
                位置误差容限，单位 m。

            orientation_tolerance:
                姿态误差容限，单位 rad。

            damping:
                DLS 阻尼系数。

            max_joint_step:
                单次迭代每个关节的最大变化量，单位 rad。

            orientation_length_scale:
                姿态误差的特征长度，单位 m/rad。

            refinement_steps:
                初值已满足容差时仍尝试的优化步数，避免连续轨迹重复采样上一解。

        返回：
            {
                "success": bool,
                "q": ndarray,
                "position_error": float,
                "orientation_error": float,
                "iterations": int,
                "message": str
            }
        """

        # ==========================================
        # 1. 输入检查
        # ==========================================

        target_position = np.asarray(
            target_position,
            dtype=float
        )

        target_rotation = np.asarray(
            target_rotation,
            dtype=float
        )

        q = np.asarray(
            q_init,
            dtype=float
        ).copy()

        if target_position.shape != (3,):

            raise ValueError(
                "target_position must have shape (3,)"
            )

        if target_rotation.shape != (3, 3):

            raise ValueError(
                "target_rotation must have shape (3, 3)"
            )

        if q.shape != (5,):

            raise ValueError(
                "q_init must contain 5 joint angles"
            )

        if not (
            np.all(np.isfinite(target_position))
            and np.all(np.isfinite(target_rotation))
            and np.all(np.isfinite(q))
        ):

            raise ValueError(
                "IK input contains NaN or Inf"
            )

        # 检查旋转矩阵是否属于 SO(3)
        if not np.allclose(
            target_rotation.T @ target_rotation,
            np.eye(3),
            atol=1e-5
        ):

            raise ValueError(
                "target_rotation is not orthogonal"
            )

        if not np.isclose(
            np.linalg.det(target_rotation),
            1.0,
            atol=1e-5
        ):

            raise ValueError(
                "target_rotation determinant must be 1"
            )

        if (
            max_iterations <= 0
            or position_tolerance <= 0
            or orientation_tolerance <= 0
            or damping <= 0
            or max_joint_step <= 0
            or orientation_length_scale <= 0
        ):

            raise ValueError(
                "IK parameters must be positive"
            )

        # ==========================================
        # 2. 初始关节配置检查
        # ==========================================

        if np.any(q < self.lower_limits):

            raise ValueError(
                "Initial configuration exceeds lower limits"
            )

        if np.any(q > self.upper_limits):

            raise ValueError(
                "Initial configuration exceeds upper limits"
            )

        # ==========================================
        # 3. 构造完整 Pinocchio 配置
        # ==========================================

        def build_full_configuration(q_arm):

            q_full = pin.neutral(
                self.model
            )

            # 设置五个机械臂关节
            q_full[self.arm_q_indices] = q_arm

            # 夹爪保持固定
            if self.gripper_q_index is not None:

                q_full[self.gripper_q_index] = (
                    gripper_position
                )

            return q_full

        # ==========================================
        # 4. 计算当前位姿和误差
        # ==========================================

        def evaluate_pose(q_arm):

            q_full = build_full_configuration(
                q_arm
            )

            pin.forwardKinematics(
                self.model,
                self.data,
                q_full
            )

            pin.updateFramePlacements(
                self.model,
                self.data
            )

            current_pose = self.data.oMf[
                self.frame_id
            ]

            current_position = (
                current_pose.translation.copy()
            )

            current_rotation = (
                current_pose.rotation.copy()
            )

            # 位置误差
            position_error_vector = (
                target_position - current_position
            )

            # 姿态误差：世界坐标系表达
            orientation_error_vector = pin.log3(
                target_rotation @ current_rotation.T
            )

            position_error = np.linalg.norm(
                position_error_vector
            )

            orientation_error = np.linalg.norm(
                orientation_error_vector
            )

            return {
                "q_full": q_full,
                "position": current_position,
                "rotation": current_rotation,
                "position_error_vector": position_error_vector,
                "orientation_error_vector": orientation_error_vector,
                "position_error": position_error,
                "orientation_error": orientation_error,
            }

        # ==========================================
        # 5. 开始 DLS 迭代
        # ==========================================

        current_damping = damping
        feasible_q = None

        success = False

        message = "Maximum iterations reached"

        iteration = 0

        for iteration in range(1, max_iterations + 1):

            # --------------------------------------
            # 5.1 计算当前位姿误差
            # --------------------------------------

            result = evaluate_pose(q)

            position_error = result[
                "position_error"
            ]

            orientation_error = result[
                "orientation_error"
            ]

            # --------------------------------------
            # 5.2 同时检查位置和姿态
            # --------------------------------------

            if (
                position_error <= position_tolerance
                and orientation_error <= orientation_tolerance
            ):
                if iteration > refinement_steps or iteration == max_iterations:
                    break
                feasible_q = q.copy()
            elif feasible_q is not None:
                # 综合误差下降时，单项误差仍可能越界，保留已满足两项约束的解。
                q = feasible_q
                break

            # --------------------------------------
            # 5.3 计算六维误差
            # --------------------------------------

            error = np.concatenate([

                result["position_error_vector"],

                orientation_length_scale
                * result["orientation_error_vector"],

            ])

            # --------------------------------------
            # 5.4 计算 Pinocchio 完整雅可比矩阵
            # --------------------------------------

            q_full = result["q_full"]

            pin.computeJointJacobians(
                self.model,
                self.data,
                q_full
            )

            pin.updateFramePlacements(
                self.model,
                self.data
            )

            J_full = pin.getFrameJacobian(
                self.model,
                self.data,
                self.frame_id,
                pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
            )

            # 只提取五个机械臂关节
            J = J_full[:, self.arm_v_indices]

            # J: 6 x 5

            # --------------------------------------
            # 5.5 对姿态雅可比进行相同的尺度变换
            # --------------------------------------

            J_weighted = J.copy()

            J_weighted[3:6, :] *= (
                orientation_length_scale
            )

            # --------------------------------------
            # 5.6 Damped Least Squares
            # --------------------------------------

            identity = np.eye(6)

            A = (
                J_weighted @ J_weighted.T
                + current_damping**2 * identity
            )

            dq = J_weighted.T @ np.linalg.solve(
                A,
                error
            )

            # 限制每个关节单次变化量
            dq = np.clip(
                dq,
                -max_joint_step,
                max_joint_step
            )

            # 当前加权误差
            current_cost = np.linalg.norm(
                error
            )

            # --------------------------------------
            # 5.7 回溯线搜索
            # --------------------------------------

            accepted = False

            for alpha in [
                1.0,
                0.5,
                0.25,
                0.125,
                0.0625,
            ]:

                # 构造完整关节速度增量
                v_full = np.zeros(
                    self.model.nv
                )

                v_full[self.arm_v_indices] = (
                    alpha * dq
                )

                # 使用 Pinocchio 积分更新
                q_candidate_full = pin.integrate(
                    self.model,
                    q_full,
                    v_full
                )

                q_candidate = (
                    q_candidate_full[self.arm_q_indices]
                )

                # 机械臂关节限位
                q_candidate = np.clip(
                    q_candidate,
                    self.lower_limits,
                    self.upper_limits
                )

                candidate_result = evaluate_pose(
                    q_candidate
                )

                candidate_error = np.concatenate([

                    candidate_result[
                        "position_error_vector"
                    ],

                    orientation_length_scale
                    * candidate_result[
                        "orientation_error_vector"
                    ],

                ])

                candidate_cost = np.linalg.norm(
                    candidate_error
                )

                # 只有误差下降才接受
                if candidate_cost < current_cost - 1e-12:

                    q = q_candidate

                    current_damping = max(
                        current_damping * 0.7,
                        1e-4
                    )

                    accepted = True

                    break

            # --------------------------------------
            # 5.8 如果没有找到更好的解
            # --------------------------------------

            if not accepted:

                current_damping *= 10.0

                if current_damping > 100.0:

                    message = (
                        "DLS stalled. Target pose may be "
                        "unreachable or near a singularity."
                    )

                    break

        # ==========================================
        # 6. 最终误差检查
        # ==========================================

        final_result = evaluate_pose(q)

        position_error = final_result[
            "position_error"
        ]

        orientation_error = final_result[
            "orientation_error"
        ]

        success = (
            position_error <= position_tolerance
            and orientation_error <= orientation_tolerance
        )

        if success:

            message = "Full pose IK converged"

        elif position_error <= position_tolerance:

            message = (
                "Position converged, but orientation "
                "constraint was not satisfied."
            )

        elif orientation_error <= orientation_tolerance:

            message = (
                "Orientation converged, but position "
                "constraint was not satisfied."
            )

        else:

            if message == "Maximum iterations reached":

                message = (
                    "Full pose IK did not converge. "
                    "Target may be unreachable for a 5-DOF robot."
                )

        # ==========================================
        # 7. 返回结果
        # ==========================================

        return {

            "success": success,

            "q": q.copy(),

            "position_error": float(
                position_error
            ),

            "orientation_error": float(
                orientation_error
            ),

            "iterations": iteration,

            "message": message,

        }
