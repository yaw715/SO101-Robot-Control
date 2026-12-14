
import numpy as np


def damped_pseudoinverse(
    jacobian,
    damping=0.05
):
    """
    阻尼最小二乘伪逆。

    J: m x n

    J# = J.T @ inv(J @ J.T + lambda^2 * I)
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

    J_pinv = (
        J.T
        @ np.linalg.solve(
            regularized,
            np.eye(m)
        )
    )

    return J_pinv


def admittance_to_joint_velocity(
    jacobian,
    desired_cartesian_velocity,
    cartesian_position_error,
    q,
    q_reference,
    cartesian_kp=4.0,
    nullspace_gain=0.2,
    damping=0.05,
    max_joint_velocity=0.25,
):
    """
    将导纳控制器的末端速度转换为关节速度。

    参数：
        jacobian:
            3x5 末端平移雅可比矩阵。

        desired_cartesian_velocity:
            导纳控制器输出的末端速度。

        cartesian_position_error:
            x_des - x_actual。

        q:
            当前五个关节角度。

        q_reference:
            初始参考关节角度。

    返回：
        qd:
            五个关节的目标角速度。
    """

    J = np.asarray(
        jacobian,
        dtype=float
    )

    q = np.asarray(
        q,
        dtype=float
    )

    q_reference = np.asarray(
        q_reference,
        dtype=float
    )

    # ==========================================
    # 1. DLS 伪逆
    # ==========================================

    J_pinv = damped_pseudoinverse(
        J,
        damping
    )

    # ==========================================
    # 2. 末端速度跟踪
    # ==========================================

    cartesian_velocity = (
        np.asarray(
            desired_cartesian_velocity
        )
        + cartesian_kp
        * np.asarray(
            cartesian_position_error
        )
    )

    qd_task = (
        J_pinv @ cartesian_velocity
    )

    # ==========================================
    # 3. 零空间投影
    # ==========================================

    identity = np.eye(
        J.shape[1]
    )

    nullspace = (
        identity - J_pinv @ J
    )

    qd_null = (
        -nullspace_gain
        * (q - q_reference)
    )

    qd = qd_task + nullspace @ qd_null

    # ==========================================
    # 4. 关节速度限制
    # ==========================================

    qd = np.clip(
        qd,
        -max_joint_velocity,
        max_joint_velocity
    )

    return qd
