
import numpy as np

from .trajectory import (
    JointTrajectory,
    as_joint_vector,
    make_time_samples,
)


def cubic_polynomial_trajectory(
    q_start,
    q_goal,
    duration,
    dt,
    v_start=None,
    v_goal=None,
):
    """
    三次多项式轨迹规划。

    边界条件：
        q(0) = q_start
        q(T) = q_goal
        qd(0) = v_start
        qd(T) = v_goal

    默认起点和终点速度为零。
    """

    # ==========================================
    # 1. 检查输入
    # ==========================================

    q_start = as_joint_vector(
        q_start,
        "q_start"
    )

    q_goal = as_joint_vector(
        q_goal,
        "q_goal"
    )

    if q_start.shape != q_goal.shape:
        raise ValueError(
            "q_start and q_goal must have the same shape"
        )

    dof = q_start.size

    duration = float(duration)

    if not np.isfinite(duration) or duration <= 0:
        raise ValueError(
            "duration must be positive"
        )

    if v_start is None:
        v_start = np.zeros(dof)

    if v_goal is None:
        v_goal = np.zeros(dof)

    v_start = as_joint_vector(
        v_start,
        "v_start"
    )

    v_goal = as_joint_vector(
        v_goal,
        "v_goal"
    )

    if v_start.shape != (dof,) or v_goal.shape != (dof,):
        raise ValueError(
            "Velocity dimensions do not match joint dimensions"
        )

    # ==========================================
    # 2. 计算多项式系数
    # ==========================================

    T = duration

    delta_q = q_goal - q_start

    a0 = q_start

    a1 = v_start

    a2 = (
        3.0 * delta_q / T**2
        - (2.0 * v_start + v_goal) / T
    )

    a3 = (
        -2.0 * delta_q / T**3
        + (v_start + v_goal) / T**2
    )

    # ==========================================
    # 3. 生成时间序列
    # ==========================================

    t = make_time_samples(
        duration,
        dt
    )

    tau = t[:, None]

    # ==========================================
    # 4. 计算位置、速度、加速度、加加速度
    # ==========================================

    q = (
        a0
        + a1 * tau
        + a2 * tau**2
        + a3 * tau**3
    )

    qd = (
        a1
        + 2.0 * a2 * tau
        + 3.0 * a3 * tau**2
    )

    qdd = (
        2.0 * a2
        + 6.0 * a3 * tau
    )

    qddd = np.broadcast_to(
        6.0 * a3,
        q.shape
    ).copy()

    return JointTrajectory(
        t=t,
        q=q,
        qd=qd,
        qdd=qdd,
        qddd=qddd,
        method="cubic_polynomial",
        metadata={
            "duration": T,
        }
    )


def quintic_polynomial_trajectory(
    q_start,
    q_goal,
    duration,
    dt,
    v_start=None,
    v_goal=None,
    a_start=None,
    a_goal=None,
):
    """
    五次多项式轨迹规划。

    边界条件：
        q(0) = q_start
        q(T) = q_goal

        qd(0) = v_start
        qd(T) = v_goal

        qdd(0) = a_start
        qdd(T) = a_goal

    默认起点和终点速度、加速度均为零。
    """

    # ==========================================
    # 1. 检查输入
    # ==========================================

    q_start = as_joint_vector(
        q_start,
        "q_start"
    )

    q_goal = as_joint_vector(
        q_goal,
        "q_goal"
    )

    if q_start.shape != q_goal.shape:
        raise ValueError(
            "q_start and q_goal must have the same shape"
        )

    dof = q_start.size

    T = float(duration)

    if not np.isfinite(T) or T <= 0:
        raise ValueError(
            "duration must be positive"
        )

    if v_start is None:
        v_start = np.zeros(dof)

    if v_goal is None:
        v_goal = np.zeros(dof)

    if a_start is None:
        a_start = np.zeros(dof)

    if a_goal is None:
        a_goal = np.zeros(dof)

    v_start = as_joint_vector(
        v_start,
        "v_start"
    )

    v_goal = as_joint_vector(
        v_goal,
        "v_goal"
    )

    a_start = as_joint_vector(
        a_start,
        "a_start"
    )

    a_goal = as_joint_vector(
        a_goal,
        "a_goal"
    )

    for name, value in [
        ("v_start", v_start),
        ("v_goal", v_goal),
        ("a_start", a_start),
        ("a_goal", a_goal),
    ]:

        if value.shape != (dof,):
            raise ValueError(
                f"{name} dimension does not match"
            )

    # ==========================================
    # 2. 计算五次多项式系数
    # ==========================================

    c0 = q_start

    c1 = v_start

    c2 = 0.5 * a_start

    # 消去已知低阶项后的边界条件
    delta_position = (
        q_goal
        - c0
        - c1 * T
        - c2 * T**2
    )

    delta_velocity = (
        v_goal
        - c1
        - 2.0 * c2 * T
    )

    delta_acceleration = (
        a_goal
        - 2.0 * c2
    )

    c3 = (
        10.0 * delta_position / T**3
        - 4.0 * delta_velocity / T**2
        + 0.5 * delta_acceleration / T
    )

    c4 = (
        -15.0 * delta_position / T**4
        + 7.0 * delta_velocity / T**3
        - delta_acceleration / T**2
    )

    c5 = (
        6.0 * delta_position / T**5
        - 3.0 * delta_velocity / T**4
        + 0.5 * delta_acceleration / T**3
    )

    # ==========================================
    # 3. 时间序列
    # ==========================================

    t = make_time_samples(
        T,
        dt
    )

    tau = t[:, None]

    # ==========================================
    # 4. 计算轨迹
    # ==========================================

    q = (
        c0
        + c1 * tau
        + c2 * tau**2
        + c3 * tau**3
        + c4 * tau**4
        + c5 * tau**5
    )

    qd = (
        c1
        + 2.0 * c2 * tau
        + 3.0 * c3 * tau**2
        + 4.0 * c4 * tau**3
        + 5.0 * c5 * tau**4
    )

    qdd = (
        2.0 * c2
        + 6.0 * c3 * tau
        + 12.0 * c4 * tau**2
        + 20.0 * c5 * tau**3
    )

    qddd = (
        6.0 * c3
        + 24.0 * c4 * tau
        + 60.0 * c5 * tau**2
    )

    return JointTrajectory(
        t=t,
        q=q,
        qd=qd,
        qdd=qdd,
        qddd=qddd,
        method="quintic_polynomial",
        metadata={
            "duration": T,
        }
    )
