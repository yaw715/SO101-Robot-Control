import numpy as np

from .qp_solver import solve_qp


def _as_vector(value, size):

    array = np.asarray(
        value,
        dtype=float
    )

    return np.broadcast_to(
        array,
        (size,)
    ).copy()


def build_velocity_qp(
    jacobian,
    desired_velocity,

    q,
    qdot_previous,
    dt,

    q_min,
    q_max,

    qdot_max,
    qddot_max,

    q_reference=None,

    task_weights=None,

    posture_gain=0.5,

    posture_weight=1e-3,

    posture_velocity_limit=0.2,

    smoothing_weight=1e-3,

    regularization=1e-6,

    joint_margin=0.01,

    x=None,

    workspace_min=None,

    workspace_max=None,

    workspace_margin=0.005,

    extra_A=None,

    extra_lower=None,

    extra_upper=None,
):
    """
    构建关节速度 QP。

    优化变量：
        qdot

    目标：
        末端速度跟踪
        + 关节姿态保持
        + 关节速度平滑

    约束：
        关节速度
        关节加速度
        关节位置
        笛卡尔工作空间
        可选额外线性约束
    """

    J = np.asarray(
        jacobian,
        dtype=float
    )

    desired_velocity = np.asarray(
        desired_velocity,
        dtype=float
    ).reshape(-1)

    q = np.asarray(
        q,
        dtype=float
    ).reshape(-1)

    qdot_previous = np.asarray(
        qdot_previous,
        dtype=float
    ).reshape(-1)

    m, n = J.shape

    if q.size != n:

        raise ValueError(
            "Joint dimension mismatch"
        )

    if desired_velocity.size != m:

        raise ValueError(
            "Task dimension mismatch"
        )

    if dt <= 0:

        raise ValueError(
            "dt must be positive"
        )

    q_min = _as_vector(q_min, n)

    q_max = _as_vector(q_max, n)

    qdot_max = _as_vector(qdot_max, n)

    qddot_max = _as_vector(qddot_max, n)

    joint_margin = _as_vector(
        joint_margin,
        n
    )

    if np.any(q_min >= q_max):

        raise ValueError(
            "Invalid joint position limits"
        )

    if np.any(qdot_max <= 0):

        raise ValueError(
            "Joint velocity limits must be positive"
        )

    if np.any(qddot_max <= 0):

        raise ValueError(
            "Joint acceleration limits must be positive"
        )

    if q_reference is None:

        q_reference = q.copy()

    else:

        q_reference = np.asarray(
            q_reference,
            dtype=float
        ).reshape(n)

    if task_weights is None:

        task_weights = np.ones(m)

    task_weights = _as_vector(
        task_weights,
        m
    )

    if np.any(task_weights <= 0):

        raise ValueError(
            "Task weights must be positive"
        )

    # ======================================
    # 1. 构造任务权重矩阵
    # ======================================

    W = np.diag(
        task_weights
    )

    # ======================================
    # 2. 关节姿态保持任务
    # ======================================

    qdot_posture = (
        posture_gain
        * (q_reference - q)
    )

    qdot_posture = np.clip(
        qdot_posture,
        -posture_velocity_limit,
        posture_velocity_limit
    )

    # ======================================
    # 3. 构造 QP 目标函数
    # ======================================

    identity = np.eye(n)

    P = (
        J.T @ W @ J

        + posture_weight * identity

        + smoothing_weight * identity

        + regularization * identity
    )

    linear = (

        -J.T @ W @ desired_velocity

        -posture_weight * qdot_posture

        -smoothing_weight * qdot_previous

    )

    # ======================================
    # 4. 关节速度约束
    # ======================================

    lower_velocity = -qdot_max

    upper_velocity = qdot_max

    # ======================================
    # 5. 关节加速度约束
    # ======================================

    lower_acceleration = (
        qdot_previous
        - qddot_max * dt
    )

    upper_acceleration = (
        qdot_previous
        + qddot_max * dt
    )

    # ======================================
    # 6. 关节位置约束
    # ======================================

    lower_position = (
        q_min
        + joint_margin
        - q
    ) / dt

    upper_position = (
        q_max
        - joint_margin
        - q
    ) / dt

    # ======================================
    # 7. 基于制动距离的速度限制
    # ======================================

    distance_to_upper = np.maximum(
        q_max - joint_margin - q,
        0.0
    )

    distance_to_lower = np.maximum(
        q - q_min - joint_margin,
        0.0
    )

    upper_stopping = np.sqrt(
        2.0 * qddot_max * distance_to_upper
    )

    lower_stopping = -np.sqrt(
        2.0 * qddot_max * distance_to_lower
    )

    # ======================================
    # 8. 合并所有关节速度约束
    # ======================================

    lower = np.maximum.reduce([

        lower_velocity,

        lower_acceleration,

        lower_position,

        lower_stopping,

    ])

    upper = np.minimum.reduce([

        upper_velocity,

        upper_acceleration,

        upper_position,

        upper_stopping,

    ])

    if np.any(lower > upper + 1e-9):

        raise ValueError(
            "Joint constraints are infeasible"
        )

    A_rows = [

        identity

    ]

    lower_rows = [

        lower

    ]

    upper_rows = [

        upper

    ]

    # ======================================
    # 9. 笛卡尔工作空间约束
    # ======================================

    if workspace_min is not None:

        workspace_min = np.asarray(
            workspace_min,
            dtype=float
        ).reshape(m)

        workspace_max = np.asarray(
            workspace_max,
            dtype=float
        ).reshape(m)

        x = np.asarray(
            x,
            dtype=float
        ).reshape(m)

        workspace_margin = _as_vector(
            workspace_margin,
            m
        )

        cartesian_lower = (
            workspace_min
            + workspace_margin
            - x
        ) / dt

        cartesian_upper = (
            workspace_max
            - workspace_margin
            - x
        ) / dt

        A_rows.append(J)

        lower_rows.append(
            cartesian_lower
        )

        upper_rows.append(
            cartesian_upper
        )

    # ======================================
    # 10. 额外约束
    # ======================================

    if extra_A is not None:

        extra_A = np.asarray(
            extra_A,
            dtype=float
        )

        extra_lower = np.asarray(
            extra_lower,
            dtype=float
        )

        extra_upper = np.asarray(
            extra_upper,
            dtype=float
        )

        if extra_A.shape[1] != n:

            raise ValueError(
                "Extra constraint dimension mismatch"
            )

        A_rows.append(
            extra_A
        )

        lower_rows.append(
            extra_lower
        )

        upper_rows.append(
            extra_upper
        )

    # ======================================
    # 11. 合并约束矩阵
    # ======================================

    A = np.vstack(
        A_rows
    )

    lower = np.concatenate(
        lower_rows
    )

    upper = np.concatenate(
        upper_rows
    )

    return (
        P,
        linear,
        A,
        lower,
        upper
    )


def desired_cartesian_trajectory(t, x_initial):
    """Stage 9/15 XY reference in metres and metres per second."""
    omega = 2 * np.pi * np.array([0.2, 0.15, 0.0])
    amplitude = np.array([0.015, 0.010, 0.0])
    return x_initial + amplitude * np.sin(omega * t), amplitude * omega * np.cos(omega * t)


def solve_velocity_qp(*, polishing=True, **kwargs):

    P, q, A, lower, upper = (
        build_velocity_qp(**kwargs)
    )

    solution = solve_qp(

        P=P,

        q=q,

        A=A,

        lower=lower,

        upper=upper,
        polishing=polishing,

    )

    return (
        solution.x,
        solution
    )


def singularity_speed_scale(
    jacobian,
    desired_velocity,
    sigma_stop=0.01,
    sigma_slow=0.05,
):
    """
    根据最小奇异值缩放任务速度。

    这是奇异性规避的初步速度调节方法，
    并不是严格的硬约束。
    """

    singular_values = np.linalg.svd(
        jacobian,
        compute_uv=False
    )

    sigma_min = float(
        singular_values[-1]
    )

    if sigma_slow <= sigma_stop:

        raise ValueError(
            "sigma_slow must exceed sigma_stop"
        )

    scale = np.clip(

        (sigma_min - sigma_stop)
        / (sigma_slow - sigma_stop),

        0.0,

        1.0

    )

    return (
        desired_velocity * scale,
        sigma_min,
        scale
    )
