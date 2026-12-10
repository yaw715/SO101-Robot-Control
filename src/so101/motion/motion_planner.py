from scipy.interpolate import CubicSpline
import numpy as np

from so101.planning import (
    JointTrajectory,
    cubic_polynomial_trajectory,
    quintic_polynomial_trajectory,
    trapezoidal_trajectory,
    s_curve_trajectory,
)

from so101.planning.trajectory import (
    as_joint_vector,
    expand_joint_limit,
)


class SO101MotionPlanner:
    """
    SO-101 运动指令规划器。

    支持：
        1. MoveJ：关节空间运动
        2. MoveL：笛卡尔空间直线运动

    本类只负责生成轨迹，不直接控制硬件。

    单位约定：
        关节位置：rad
        关节速度：rad/s
        关节加速度：rad/s^2
        关节加加速度：rad/s^3

        笛卡尔位置：m
        笛卡尔速度：m/s
        笛卡尔加速度：m/s^2
        笛卡尔加加速度：m/s^3
    """

    ARM_DOF = 5

    def __init__(self, robot_model):

        self.robot = robot_model

        self.lower_limits, self.upper_limits = (
            self.robot.get_joint_limits()
        )

    # ==================================================
    # 1. 检查关节配置
    # ==================================================

    def _validate_joint_position(
        self,
        q,
        name="joint_position"
    ):
        """
        检查五关节配置及关节位置限位。
        """

        q = as_joint_vector(
            q,
            name
        )

        if q.shape != (self.ARM_DOF,):

            raise ValueError(
                f"{name} must contain 5 values"
            )

        if np.any(q < self.lower_limits):

            raise ValueError(
                f"{name} exceeds lower joint limits"
            )

        if np.any(q > self.upper_limits):

            raise ValueError(
                f"{name} exceeds upper joint limits"
            )

        return q

    # ==================================================
    # 2. 检查轨迹位置限制
    # ==================================================

    def _check_trajectory_position(self, trajectory):

        q_min = np.min(
            trajectory.q,
            axis=0
        )

        q_max = np.max(
            trajectory.q,
            axis=0
        )

        if np.any(q_min < self.lower_limits - 1e-8):

            raise ValueError(
                "Trajectory exceeds lower joint limits"
            )

        if np.any(q_max > self.upper_limits + 1e-8):

            raise ValueError(
                "Trajectory exceeds upper joint limits"
            )

    # ==================================================
    # 3. 检查速度、加速度、加加速度限制
    # ==================================================

    @staticmethod
    def _check_motion_limit(
        values,
        limits,
        name,
        tolerance=1e-5
    ):
        """
        检查每个关节的运动量是否超过限制。
        """

        if values is None:
            return

        max_values = np.max(
            np.abs(values),
            axis=0
        )

        ratios = max_values / limits

        if np.any(ratios > 1.0 + tolerance):

            raise ValueError(
                f"{name} exceeds limits. "
                f"Maximum values: {max_values}, "
                f"Limits: {limits}"
            )

    # ==================================================
    # 4. MoveJ：关节空间运动
    # ==================================================

    def movej(
        self,
        q_start,
        q_goal,
        method="s_curve",
        dt=0.01,
        duration=None,
        velocity_limits=None,
        acceleration_limits=None,
        jerk_limits=None,
    ):
        """
        MoveJ 关节空间运动规划。

        参数：
            q_start:
                起始五关节角度，rad。

            q_goal:
                目标五关节角度，rad。

            method:
                cubic
                quintic
                trapezoidal
                s_curve

            dt:
                轨迹采样周期，s。

            duration:
                三次和五次多项式需要指定运动时间。
                梯形和 S 曲线自动计算时间。

            velocity_limits:
                五关节最大速度，rad/s。

            acceleration_limits:
                五关节最大加速度，rad/s^2。

            jerk_limits:
                五关节最大加加速度，rad/s^3。

        返回：
            JointTrajectory
        """

        # ==========================================
        # 1. 检查输入
        # ==========================================

        q_start = self._validate_joint_position(
            q_start,
            "q_start"
        )

        q_goal = self._validate_joint_position(
            q_goal,
            "q_goal"
        )

        if np.allclose(q_start, q_goal):

            raise ValueError(
                "Start and goal configurations are identical"
            )

        # ==========================================
        # 2. 检查运动限制
        # ==========================================

        if velocity_limits is None:

            raise ValueError(
                "velocity_limits must be provided"
            )

        if acceleration_limits is None:

            raise ValueError(
                "acceleration_limits must be provided"
            )

        velocity_limits = expand_joint_limit(
            velocity_limits,
            self.ARM_DOF,
            "velocity_limits"
        )

        acceleration_limits = expand_joint_limit(
            acceleration_limits,
            self.ARM_DOF,
            "acceleration_limits"
        )

        if jerk_limits is not None:

            jerk_limits = expand_joint_limit(
                jerk_limits,
                self.ARM_DOF,
                "jerk_limits"
            )

        method = method.lower().replace("-", "_")

        # ==========================================
        # 3. 选择轨迹规划算法
        # ==========================================

        if method == "cubic":

            if duration is None:

                raise ValueError(
                    "Cubic polynomial requires duration"
                )

            trajectory = cubic_polynomial_trajectory(
                q_start=q_start,
                q_goal=q_goal,
                duration=duration,
                dt=dt,
            )

        elif method == "quintic":

            if duration is None:

                raise ValueError(
                    "Quintic polynomial requires duration"
                )

            trajectory = quintic_polynomial_trajectory(
                q_start=q_start,
                q_goal=q_goal,
                duration=duration,
                dt=dt,
            )

        elif method == "trapezoidal":

            trajectory = trapezoidal_trajectory(
                q_start=q_start,
                q_goal=q_goal,
                velocity_limits=velocity_limits,
                acceleration_limits=acceleration_limits,
                dt=dt,
            )

        elif method == "s_curve":

            if jerk_limits is None:

                raise ValueError(
                    "S-curve requires jerk_limits"
                )

            trajectory = s_curve_trajectory(
                q_start=q_start,
                q_goal=q_goal,
                velocity_limits=velocity_limits,
                acceleration_limits=acceleration_limits,
                jerk_limits=jerk_limits,
                dt=dt,
            )

        else:

            raise ValueError(
                f"Unsupported motion method: {method}"
            )

        # ==========================================
        # 4. 轨迹位置限位检查
        # ==========================================

        self._check_trajectory_position(
            trajectory
        )

        # ==========================================
        # 5. 速度和加速度限制检查
        # ==========================================

        self._check_motion_limit(
            trajectory.qd,
            velocity_limits,
            "Joint velocity"
        )

        self._check_motion_limit(
            trajectory.qdd,
            acceleration_limits,
            "Joint acceleration"
        )

        # ==========================================
        # 6. 加加速度限制检查
        # ==========================================

        if (
            trajectory.qddd is not None
            and jerk_limits is not None
        ):

            self._check_motion_limit(
                trajectory.qddd,
                jerk_limits,
                "Joint jerk"
            )

        # ==========================================
        # 7. 记录运动信息
        # ==========================================

        trajectory.metadata.update({

            "command": "MoveJ",

            "planning_method": method,

            "start_configuration": q_start.copy(),

            "goal_configuration": q_goal.copy(),

        })

        return trajectory

    # ==================================================
    # 5. MoveL：笛卡尔空间直线运动
    # ==================================================

    def movel(
        self,
        q_start,
        target_position,
        dt=0.01,
        cartesian_velocity_limit=0.05,
        cartesian_acceleration_limit=0.2,
        cartesian_jerk_limit=2.0,
        joint_velocity_limits=None,
        joint_acceleration_limits=None,
        joint_jerk_limits=None,
        ik_tolerance=1e-5,
        max_ik_iterations=300,
        max_time_scaling_iterations=10,
    ):
        """
        MoveL 笛卡尔 XYZ 直线运动规划。

        输入：
            q_start:
                当前五关节角度，rad。

            target_position:
                目标末端 XYZ 位置，m。

            dt:
                轨迹采样周期，s。

            cartesian_velocity_limit:
                末端最大线速度，m/s。

            cartesian_acceleration_limit:
                末端最大线加速度，m/s^2。

            cartesian_jerk_limit:
                末端最大线加加速度，m/s^3。

            joint_velocity_limits:
                五个关节的最大速度，rad/s。

            joint_acceleration_limits:
                五个关节的最大加速度，rad/s^2。

            joint_jerk_limits:
                五个关节的最大加加速度，rad/s^3。

        输出：
            JointTrajectory

        说明：
            1. 末端沿 XYZ 直线运动。
            2. 通过连续热启动进行数值 IK。
            3. 使用 S 曲线进行路径时间标定。
            4. 自动进行时间缩放，检查关节运动限制。
            5. 不约束完整末端姿态。
        """

        # ==========================================
        # 1. 检查输入
        # ==========================================

        q_start = self._validate_joint_position(
            q_start,
            "q_start"
        )

        target_position = np.asarray(
            target_position,
            dtype=float
        )

        if target_position.shape != (3,):

            raise ValueError(
                "target_position must contain 3 values"
            )

        if not np.all(np.isfinite(target_position)):

            raise ValueError(
                "target_position contains invalid values"
            )

        # ==========================================
        # 2. 检查笛卡尔运动限制
        # ==========================================

        cartesian_limits = [
            cartesian_velocity_limit,
            cartesian_acceleration_limit,
            cartesian_jerk_limit,
        ]

        for value in cartesian_limits:

            if not np.isfinite(value) or value <= 0:

                raise ValueError(
                    "Cartesian motion limits must be positive"
                )

        # ==========================================
        # 3. 检查关节运动限制
        # ==========================================

        if (
            joint_velocity_limits is None
            or joint_acceleration_limits is None
            or joint_jerk_limits is None
        ):

            raise ValueError(
                "MoveL requires joint velocity, "
                "acceleration and jerk limits"
            )

        joint_velocity_limits = expand_joint_limit(
            joint_velocity_limits,
            self.ARM_DOF,
            "joint_velocity_limits"
        )

        joint_acceleration_limits = expand_joint_limit(
            joint_acceleration_limits,
            self.ARM_DOF,
            "joint_acceleration_limits"
        )

        joint_jerk_limits = expand_joint_limit(
            joint_jerk_limits,
            self.ARM_DOF,
            "joint_jerk_limits"
        )

        # ==========================================
        # 4. 获取起始末端位置
        # ==========================================

        start_pose = self.robot.forward_kinematics(
            q_start
        )

        start_position = start_pose["position"]

        # 笛卡尔直线位移
        delta_position = (
            target_position - start_position
        )

        # 直线长度
        path_length = np.linalg.norm(
            delta_position
        )

        if path_length < 1e-9:

            raise ValueError(
                "Start and target Cartesian positions are identical"
            )

        
        # ==========================================
        # 4.1 预计算固定的关节空间几何路径
        # ==========================================

        # 注意：
        # 这里的路径采样与时间无关。
        # 后续无论进行多少次时间缩放，
        # 都不再重复求解 IK。

        num_path_points = 101

        path_s = np.linspace(
            0.0,
            1.0,
            num_path_points
        )

        # 生成固定的笛卡尔直线路径
        path_positions = (
            start_position[None, :]
            + path_s[:, None]
            * delta_position[None, :]
        )

        # 保存每个路径点对应的关节配置
        q_geometry = np.zeros((
            num_path_points,
            self.ARM_DOF
        ))

        # 起始点配置已知
        q_geometry[0] = q_start

        # 连续 IK 热启动
        q_seed = q_start.copy()

        max_ik_iterations_used = 0

        for i in range(1, num_path_points):

            ik_result = (
                self.robot.inverse_kinematics_position(

                    target_position=path_positions[i],

                    q_init=q_seed,

                    max_iterations=max_ik_iterations,

                    tolerance=ik_tolerance,

                    damping=0.02,

                    max_joint_step=0.1,
                )
            )

            if not ik_result["success"]:

                raise RuntimeError(
                    "MoveL geometry IK failed. "
                    f"Waypoint: {i}/{num_path_points - 1}, "
                    f"Position error: "
                    f"{ik_result['error']:.8f} m"
                )

            q_current = ik_result["q"]

            q_geometry[i] = q_current

            q_seed = q_current.copy()

            max_ik_iterations_used = max(
                max_ik_iterations_used,
                ik_result["iterations"]
            )

        # ==========================================
        # 4.2 使用三次样条拟合 q(s)
        # ==========================================

        q_spline = CubicSpline(
            path_s,
            q_geometry,
            axis=0
        )

        # 检查固定几何路径的关节限位
        dense_s = np.linspace(
            0.0,
            1.0,
            1001
        )

        dense_q = q_spline(dense_s)

        if np.any(
            dense_q < self.lower_limits - 1e-8
        ):

            raise RuntimeError(
                "Interpolated MoveL path exceeds lower joint limits"
            )

        if np.any(
            dense_q > self.upper_limits + 1e-8
        ):

            raise RuntimeError(
                "Interpolated MoveL path exceeds upper joint limits"
            )


        # ==========================================
        # 5. 转换成归一化路径参数限制
        # ==========================================

        # p(s) = p0 + s * delta_position
        #
        # |dp/dt| = path_length * |ds/dt|
        #
        # 因此：
        # s_dot_max = v_cart_max / path_length

        path_velocity_limit = (
            cartesian_velocity_limit
            / path_length
        )

        path_acceleration_limit = (
            cartesian_acceleration_limit
            / path_length
        )

        path_jerk_limit = (
            cartesian_jerk_limit
            / path_length
        )

        # ==========================================
        # 6. 开始时间缩放迭代
        # ==========================================

        time_scale = 1.0

        final_result = None

        last_ratios = None

        for scale_iteration in range(
            max_time_scaling_iterations
        ):

            # --------------------------------------
            # 6.1 生成归一化 S 曲线路径
            # --------------------------------------

            # 时间扩大 k 倍时：
            #
            # 速度限制除以 k
            # 加速度限制除以 k^2
            # 加加速度限制除以 k^3

            scalar_trajectory = s_curve_trajectory(
                q_start=np.array([0.0]),
                q_goal=np.array([1.0]),

                velocity_limits=np.array([
                    path_velocity_limit / time_scale
                ]),

                acceleration_limits=np.array([
                    path_acceleration_limit
                    / time_scale**2
                ]),

                jerk_limits=np.array([
                    path_jerk_limit
                    / time_scale**3
                ]),

                dt=dt,
            )

            # 如果采样点太少，减小采样周期
            if scalar_trajectory.t.size < 5:

                smaller_dt = (
                    scalar_trajectory.duration / 4.0
                )

                scalar_trajectory = s_curve_trajectory(
                    q_start=np.array([0.0]),
                    q_goal=np.array([1.0]),

                    velocity_limits=np.array([
                        path_velocity_limit / time_scale
                    ]),

                    acceleration_limits=np.array([
                        path_acceleration_limit
                        / time_scale**2
                    ]),

                    jerk_limits=np.array([
                        path_jerk_limit
                        / time_scale**3
                    ]),

                    dt=smaller_dt,
                )

            t = scalar_trajectory.t

            s = scalar_trajectory.q[:, 0]

            sd = scalar_trajectory.qd[:, 0]

            sdd = scalar_trajectory.qdd[:, 0]

            sj = scalar_trajectory.qddd[:, 0]

            
            # ======================================
            # 6.2 生成笛卡尔直线路径
            # ======================================

            desired_positions = (
                start_position[None, :]
                + s[:, None]
                * delta_position[None, :]
            )

            # ======================================
            # 6.3 从固定几何路径中获取关节轨迹
            # ======================================

            # q(s)
            q_path = q_spline(s)

            # dq/ds
            q_s = q_spline(
                s,
                1
            )

            # d²q/ds²
            q_ss = q_spline(
                s,
                2
            )

            # d³q/ds³
            q_sss = q_spline(
                s,
                3
            )

            # ======================================
            # 6.4 检查关节位置限制
            # ======================================

            q_min = np.min(
                q_path,
                axis=0
            )

            q_max = np.max(
                q_path,
                axis=0
            )

            if np.any(
                q_min < self.lower_limits - 1e-8
            ):

                raise ValueError(
                    "Trajectory exceeds lower joint limits"
                )

            if np.any(
                q_max > self.upper_limits + 1e-8
            ):

                raise ValueError(
                    "Trajectory exceeds upper joint limits"
                )

            # ======================================
            # 6.5 利用链式法则计算关节速度
            # ======================================

            qd = (
                q_s
                * sd[:, None]
            )

            # ======================================
            # 6.6 计算关节加速度
            # ======================================

            qdd = (
                q_ss
                * sd[:, None]**2

                + q_s
                * sdd[:, None]
            )

            # ======================================
            # 6.7 计算关节加加速度
            # ======================================

            qddd = (
                q_sss
                * sd[:, None]**3

                + 3.0
                * q_ss
                * (sd * sdd)[:, None]

                + q_s
                * sj[:, None]
            )

            # ======================================
            # 6.9 检查关节运动限制
            # ======================================

            max_velocity = np.max(
                np.abs(qd),
                axis=0
            )

            max_acceleration = np.max(
                np.abs(qdd),
                axis=0
            )

            max_jerk = np.max(
                np.abs(qddd),
                axis=0
            )

            velocity_ratio = np.max(
                max_velocity / joint_velocity_limits
            )

            acceleration_ratio = np.max(
                max_acceleration / joint_acceleration_limits
            )

            jerk_ratio = np.max(
                max_jerk / joint_jerk_limits
            )

            last_ratios = {
                "velocity": velocity_ratio,
                "acceleration": acceleration_ratio,
                "jerk": jerk_ratio,
            }

            print(
                f"[MoveL] Iteration {scale_iteration + 1:02d} | "
                f"Time scale: {time_scale:.4f} | "
                f"Velocity: {velocity_ratio:.4f} | "
                f"Acceleration: {acceleration_ratio:.4f} | "
                f"Jerk: {jerk_ratio:.4f}"
            )

            # ======================================
            # 6.10 计算需要的时间缩放比例
            # ======================================

            required_scale = max(
                velocity_ratio,

                np.sqrt(
                    acceleration_ratio
                ),

                np.cbrt(
                    jerk_ratio
                ),

                1.0,
            )

            # 留出 5% 数值余量
            if required_scale <= 1.0:

                final_result = {
                    "t": t,
                    "q": q_path,
                    "qd": qd,
                    "qdd": qdd,
                    "qddd": qddd,
                    "s": s,
                    "desired_positions": desired_positions,
                    "max_ik_iterations": max_ik_iterations_used,
                    "time_scale": time_scale,
                    "ratios": last_ratios,
                }

                break

            # 延长运动时间，重新计算
            time_scale *= (
                required_scale * 1.05
            )

        # ==========================================
        # 7. 判断时间缩放是否成功
        # ==========================================

        if final_result is None:

            raise RuntimeError(
                "MoveL time scaling failed to satisfy "
                f"joint limits after {max_time_scaling_iterations} "
                f"iterations. Last ratios: {last_ratios}"
            )

        # ==========================================
        # 8. 验证末端实际路径误差
        # ==========================================

        actual_positions = np.array([

            self.robot.forward_kinematics(q)["position"]

            for q in final_result["q"]

        ])

        cartesian_errors = np.linalg.norm(
            actual_positions
            - final_result["desired_positions"],
            axis=1
        )

        max_cartesian_error = np.max(
            cartesian_errors
        )

        # ==========================================
        # 9. 构造统一轨迹对象
        # ==========================================

        trajectory = JointTrajectory(
            t=final_result["t"],

            q=final_result["q"],

            qd=final_result["qd"],

            qdd=final_result["qdd"],

            qddd=final_result["qddd"],

            method="movel_s_curve",

            metadata={

                "command": "MoveL",

                "planning_method": "s_curve",

                "start_configuration": q_start.copy(),

                "start_position": start_position.copy(),

                "target_position": target_position.copy(),

                "cartesian_path_length": float(path_length),

                "max_cartesian_error": float(
                    max_cartesian_error
                ),

                "time_scale": final_result["time_scale"],

                "max_ik_iterations": (
                    final_result["max_ik_iterations"]
                ),

                "velocity_ratio": final_result["ratios"]["velocity"],

                "acceleration_ratio": (
                    final_result["ratios"]["acceleration"]
                ),

                "jerk_ratio": final_result["ratios"]["jerk"],

            }
        )

        return trajectory
