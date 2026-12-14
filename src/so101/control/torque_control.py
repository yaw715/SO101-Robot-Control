import numpy as np


def damped_pseudoinverse(
    jacobian,
    damping=0.02,
):
    """
    阻尼最小二乘伪逆。
    """

    J = np.asarray(
        jacobian,
        dtype=float
    )

    m = J.shape[0]

    regularized = (
        J @ J.T
        + damping ** 2 * np.eye(m)
    )

    return (
        J.T
        @ np.linalg.solve(
            regularized,
            np.eye(m)
        )
    )


def compute_nullspace_torque(
    jacobian,
    q,
    qd,
    q_reference,
    stiffness,
    damping,
    dls_damping=0.02,
):
    """
    计算零空间关节姿态保持力矩。

    tau_null = N_tau * tau_posture
    """

    J = np.asarray(
        jacobian,
        dtype=float
    )

    q = np.asarray(q, dtype=float)

    qd = np.asarray(qd, dtype=float)

    q_reference = np.asarray(
        q_reference,
        dtype=float
    )

    stiffness = np.asarray(
        stiffness,
        dtype=float
    )

    damping = np.asarray(
        damping,
        dtype=float
    )

    # ======================================
    # 1. DLS 伪逆
    # ======================================

    J_pinv = damped_pseudoinverse(
        J,
        dls_damping
    )

    # ======================================
    # 2. 力矩空间零空间投影矩阵
    # ======================================

    n = J.shape[1]

    identity = np.eye(n)

    N_tau = (
        identity
        - J.T @ J_pinv.T
    )

    # ======================================
    # 3. 关节姿态保持力矩
    # ======================================

    tau_posture = (
        stiffness * (q_reference - q)
        - damping * qd
    )

    # ======================================
    # 4. 投影到零空间
    # ======================================

    tau_null = (
        N_tau @ tau_posture
    )

    return tau_null


def compute_impedance_torque(
    jacobian,
    cartesian_force,
    bias_torque,
    q,
    qd,
    q_reference,
    nullspace_stiffness,
    nullspace_damping,
    dls_damping=0.02,
):
    """
    计算完整关节控制力矩。

    tau =
        tau_bias
        + J.T @ F_cmd
        + tau_null
    """

    J = np.asarray(
        jacobian,
        dtype=float
    )

    force = np.asarray(
        cartesian_force,
        dtype=float
    )

    bias = np.asarray(
        bias_torque,
        dtype=float
    )

    # ======================================
    # 1. 笛卡尔力映射
    # ======================================

    tau_task = (
        J.T @ force
    )

    # ======================================
    # 2. 零空间力矩
    # ======================================

    tau_null = compute_nullspace_torque(

        jacobian=J,

        q=q,

        qd=qd,

        q_reference=q_reference,

        stiffness=nullspace_stiffness,

        damping=nullspace_damping,

        dls_damping=dls_damping,

    )

    # ======================================
    # 3. 合成控制力矩
    # ======================================

    tau_command = (
        bias
        + tau_task
        + tau_null
    )

    return (
        tau_command,
        tau_task,
        tau_null
    )


def limit_torque(
    torque,
    previous_torque,
    torque_limit,
    torque_rate_limit,
    dt,
):
    """
    关节力矩限幅和力矩变化率限制。

    注意：
        torque_limit 必须来自经过验证的
        执行器或仿真模型参数。
    """

    torque = np.asarray(
        torque,
        dtype=float
    )

    previous_torque = np.asarray(
        previous_torque,
        dtype=float
    )

    torque_limit = np.asarray(
        torque_limit,
        dtype=float
    )

    torque_rate_limit = np.asarray(
        torque_rate_limit,
        dtype=float
    )

    # 1. 力矩限幅
    saturated = np.clip(
        torque,
        -torque_limit,
        torque_limit
    )

    # 2. 力矩变化率限制
    max_delta = (
        torque_rate_limit * dt
    )

    limited = previous_torque + np.clip(
        saturated - previous_torque,
        -max_delta,
        max_delta
    )

    was_saturated = not np.allclose(
        torque,
        limited
    )

    return limited, was_saturated