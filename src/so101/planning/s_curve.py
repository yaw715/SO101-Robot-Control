
import numpy as np

from .trajectory import (
    JointTrajectory,
    as_joint_vector,
    expand_joint_limit,
    make_time_samples,
)


def _acceleration_phase(
    peak_velocity,
    max_acceleration,
    max_jerk,
):
    """
    计算从零速度加速到 peak_velocity 的时间参数。

    返回：
        t_jerk: 加加速度阶段持续时间
        t_acceleration: 恒加速度阶段持续时间
    """

    velocity_threshold = (
        max_acceleration**2 / max_jerk
    )

    if peak_velocity <= velocity_threshold:

        # 加速度尚未达到最大值
        # 没有恒加速度阶段

        t_jerk = np.sqrt(
            peak_velocity / max_jerk
        )

        t_acceleration = 0.0

    else:

        # 加速度达到最大值

        t_jerk = (
            max_acceleration / max_jerk
        )

        t_acceleration = (
            peak_velocity / max_acceleration
            - t_jerk
        )

    return t_jerk, max(
        float(t_acceleration),
        0.0
    )


def _acceleration_distance(
    peak_velocity,
    max_acceleration,
    max_jerk,
):
    """
    计算加速到指定峰值速度所需的位移。
    """

    t_jerk, t_acceleration = _acceleration_phase(
        peak_velocity,
        max_acceleration,
        max_jerk
    )

    acceleration_time = (
        2.0 * t_jerk + t_acceleration
    )

    return (
        0.5
        * peak_velocity
        * acceleration_time
    )


def _solve_peak_velocity(
    path_length,
    max_velocity,
    max_acceleration,
    max_jerk,
):
    """
    根据路径长度和运动限制求解峰值速度。

    如果能达到最大速度，则返回最大速度。
    否则通过二分法求解较低的峰值速度。
    """

    full_speed_distance = (
        2.0
        * _acceleration_distance(
            max_velocity,
            max_acceleration,
            max_jerk
        )
    )

    # 可以达到最大速度
    if full_speed_distance <= path_length:

        peak_velocity = max_velocity

        cruise_distance = (
            path_length - full_speed_distance
        )

        cruise_time = (
            cruise_distance / peak_velocity
        )

        return peak_velocity, cruise_time

    # ==========================================
    # 无匀速阶段：通过二分法寻找峰值速度
    # ==========================================

    low = 0.0

    high = max_velocity

    for _ in range(80):

        mid = 0.5 * (low + high)

        required_distance = (
            2.0
            * _acceleration_distance(
                mid,
                max_acceleration,
                max_jerk
            )
        )

        if required_distance > path_length:

            high = mid

        else:

            low = mid

    peak_velocity = 0.5 * (low + high)

    cruise_time = 0.0

    return peak_velocity, cruise_time


def s_curve_trajectory(
    q_start,
    q_goal,
    velocity_limits,
    acceleration_limits,
    jerk_limits,
    dt=0.01,
):
    """
    五关节同步七段式 S 曲线轨迹规划。

    输入：
        q_start: 起始关节角度，rad
        q_goal: 目标关节角度，rad
        velocity_limits: 最大关节速度，rad/s
        acceleration_limits: 最大关节加速度，rad/s^2
        jerk_limits: 最大关节加加速度，rad/s^3
        dt: 采样周期，s

    输出：
        JointTrajectory

    特点：
        1. 五关节同步运动。
        2. 起点和终点速度为零。
        3. 起点和终点加速度为零。
        4. 速度、加速度、加加速度均受限制。
    """

    # ==========================================
    # 1. 输入检查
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
            "Joint dimensions do not match"
        )

    dof = q_start.size

    velocity_limits = expand_joint_limit(
        velocity_limits,
        dof,
        "velocity_limits"
    )

    acceleration_limits = expand_joint_limit(
        acceleration_limits,
        dof,
        "acceleration_limits"
    )

    jerk_limits = expand_joint_limit(
        jerk_limits,
        dof,
        "jerk_limits"
    )

    delta_q = q_goal - q_start

    moving = np.abs(delta_q) > 1e-12

    if not np.any(moving):
        raise ValueError(
            "No joint displacement"
        )

    # ==========================================
    # 2. 将五关节约束转换成路径参数约束
    # ==========================================

    abs_delta_q = np.abs(delta_q[moving])

    path_velocity_limit = np.min(
        velocity_limits[moving] / abs_delta_q
    )

    path_acceleration_limit = np.min(
        acceleration_limits[moving] / abs_delta_q
    )

    path_jerk_limit = np.min(
        jerk_limits[moving] / abs_delta_q
    )

    vmax = float(path_velocity_limit)

    amax = float(path_acceleration_limit)

    jmax = float(path_jerk_limit)

    # ==========================================
    # 3. 求解峰值速度
    # ==========================================

    path_length = 1.0

    peak_velocity, t_cruise = _solve_peak_velocity(
        path_length,
        vmax,
        amax,
        jmax
    )

    # ==========================================
    # 4. 计算七段时间
    # ==========================================

    t_jerk, t_acceleration = _acceleration_phase(
        peak_velocity,
        amax,
        jmax
    )

    phase_durations = np.array([
        t_jerk,
        t_acceleration,
        t_jerk,
        t_cruise,
        t_jerk,
        t_acceleration,
        t_jerk,
    ])

    phase_jerks = np.array([
        jmax,
        0.0,
        -jmax,
        0.0,
        -jmax,
        0.0,
        jmax,
    ])

    duration = float(
        np.sum(phase_durations)
    )

    # ==========================================
    # 5. 预计算每个阶段的起始状态
    # ==========================================

    phase_start_times = []

    phase_start_states = []

    position = 0.0

    velocity = 0.0

    acceleration = 0.0

    current_time = 0.0

    for phase_duration, jerk in zip(
        phase_durations,
        phase_jerks
    ):

        phase_start_times.append(
            current_time
        )

        phase_start_states.append((
            position,
            velocity,
            acceleration
        ))

        # 常加加速度积分
        position = (
            position
            + velocity * phase_duration
            + 0.5 * acceleration * phase_duration**2
            + jerk * phase_duration**3 / 6.0
        )

        velocity = (
            velocity
            + acceleration * phase_duration
            + 0.5 * jerk * phase_duration**2
        )

        acceleration = (
            acceleration
            + jerk * phase_duration
        )

        current_time += phase_duration

    phase_start_times = np.asarray(
        phase_start_times
    )

    phase_end_times = np.cumsum(
        phase_durations
    )

    # ==========================================
    # 6. 时间采样
    # ==========================================

    t = make_time_samples(
        duration,
        dt
    )

    s = np.zeros_like(t)

    sd = np.zeros_like(t)

    sdd = np.zeros_like(t)

    sj = np.zeros_like(t)

    # ==========================================
    # 7. 根据当前时间计算路径状态
    # ==========================================

    for i, current_t in enumerate(t):

        # 精确设置终点状态
        if current_t >= duration - 1e-12:

            s[i] = 1.0

            sd[i] = 0.0

            sdd[i] = 0.0

            sj[i] = 0.0

            continue

        # 确定当前属于哪个阶段
        phase_index = np.searchsorted(
            phase_end_times,
            current_t,
            side="right"
        )

        phase_index = min(
            phase_index,
            6
        )

        # 当前阶段局部时间
        tau = (
            current_t
            - phase_start_times[phase_index]
        )

        # 当前阶段起始状态
        s0, v0, a0 = phase_start_states[
            phase_index
        ]

        jerk = phase_jerks[
            phase_index
        ]

        # 位置
        s[i] = (
            s0
            + v0 * tau
            + 0.5 * a0 * tau**2
            + jerk * tau**3 / 6.0
        )

        # 速度
        sd[i] = (
            v0
            + a0 * tau
            + 0.5 * jerk * tau**2
        )

        # 加速度
        sdd[i] = (
            a0
            + jerk * tau
        )

        # 加加速度
        sj[i] = jerk

    # ==========================================
    # 8. 数值保护
    # ==========================================

    s = np.clip(
        s,
        0.0,
        1.0
    )

    # ==========================================
    # 9. 映射到五个关节
    # ==========================================

    q = (
        q_start[None, :]
        + s[:, None] * delta_q[None, :]
    )

    qd = (
        sd[:, None]
        * delta_q[None, :]
    )

    qdd = (
        sdd[:, None]
        * delta_q[None, :]
    )

    qddd = (
        sj[:, None]
        * delta_q[None, :]
    )

    return JointTrajectory(
        t=t,
        q=q,
        qd=qd,
        qdd=qdd,
        qddd=qddd,
        method="s_curve",
        metadata={
            "duration": duration,
            "peak_velocity": peak_velocity,
            "t_jerk": t_jerk,
            "t_acceleration": t_acceleration,
            "t_cruise": t_cruise,
            "path_velocity_limit": vmax,
            "path_acceleration_limit": amax,
            "path_jerk_limit": jmax,
        }
    )