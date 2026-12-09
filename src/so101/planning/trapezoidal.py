
import numpy as np

from .trajectory import (
    JointTrajectory,
    as_joint_vector,
    expand_joint_limit,
    make_time_samples,
)


def trapezoidal_trajectory(
    q_start,
    q_goal,
    velocity_limits,
    acceleration_limits,
    dt=0.01,
):
    """
    五关节同步梯形速度轨迹规划。

    采用统一路径参数：

        q(t) = q_start + s(t) * (q_goal - q_start)

    输入：
        q_start: 起始关节角度，rad
        q_goal: 目标关节角度，rad
        velocity_limits: 各关节最大速度，rad/s
        acceleration_limits: 各关节最大加速度，rad/s^2
        dt: 采样周期，s

    输出：
        JointTrajectory

    注意：
        自动判断梯形速度或三角速度。
        默认起点、终点速度均为零。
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

    delta_q = q_goal - q_start

    moving = np.abs(delta_q) > 1e-12

    if not np.any(moving):
        raise ValueError(
            "No joint displacement"
        )

    # ==========================================
    # 2. 转换为统一路径参数限制
    # ==========================================

    path_velocity_limit = np.min(
        velocity_limits[moving]
        / np.abs(delta_q[moving])
    )

    path_acceleration_limit = np.min(
        acceleration_limits[moving]
        / np.abs(delta_q[moving])
    )

    vmax = path_velocity_limit

    amax = path_acceleration_limit

    # ==========================================
    # 3. 判断梯形速度还是三角速度
    # ==========================================

    # 达到最大速度后，加速和减速总距离为：
    # D = vmax^2 / amax
    #
    # 这里路径总长度为 1。

    if vmax**2 / amax >= 1.0:

        # 三角速度曲线
        peak_velocity = np.sqrt(amax)

        t_acc = peak_velocity / amax

        t_cruise = 0.0

        profile_type = "triangular"

    else:

        # 梯形速度曲线
        peak_velocity = vmax

        t_acc = peak_velocity / amax

        t_cruise = (
            1.0 - peak_velocity**2 / amax
        ) / peak_velocity

        profile_type = "trapezoidal"

    duration = 2.0 * t_acc + t_cruise

    # ==========================================
    # 4. 生成时间序列
    # ==========================================

    t = make_time_samples(
        duration,
        dt
    )

    s = np.zeros_like(t)

    sd = np.zeros_like(t)

    sdd = np.zeros_like(t)

    # ==========================================
    # 5. 加速阶段
    # ==========================================

    acceleration_mask = t < t_acc

    tau = t[acceleration_mask]

    s[acceleration_mask] = (
        0.5 * amax * tau**2
    )

    sd[acceleration_mask] = (
        amax * tau
    )

    sdd[acceleration_mask] = amax

    # ==========================================
    # 6. 匀速阶段
    # ==========================================

    cruise_start = t_acc

    cruise_end = t_acc + t_cruise

    cruise_mask = (
        (t >= cruise_start)
        & (t < cruise_end)
    )

    tau = t[cruise_mask] - cruise_start

    s_acc = 0.5 * amax * t_acc**2

    s[cruise_mask] = (
        s_acc + peak_velocity * tau
    )

    sd[cruise_mask] = peak_velocity

    sdd[cruise_mask] = 0.0

    # ==========================================
    # 7. 减速阶段
    # ==========================================

    deceleration_mask = t >= cruise_end

    tau = t[deceleration_mask] - cruise_end

    s_cruise_start = (
        s_acc + peak_velocity * t_cruise
    )

    s[deceleration_mask] = (
        s_cruise_start
        + peak_velocity * tau
        - 0.5 * amax * tau**2
    )

    sd[deceleration_mask] = (
        peak_velocity - amax * tau
    )

    sdd[deceleration_mask] = -amax

    # ==========================================
    # 8. 修正最终状态
    # ==========================================

    s[-1] = 1.0

    sd[-1] = 0.0

    sdd[-1] = 0.0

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

    return JointTrajectory(
        t=t,
        q=q,
        qd=qd,
        qdd=qdd,
        qddd=None,
        method="trapezoidal",
        metadata={
            "profile_type": profile_type,
            "t_acc": t_acc,
            "t_cruise": t_cruise,
            "duration": duration,
            "path_velocity_limit": vmax,
            "path_acceleration_limit": amax,
            "peak_velocity": peak_velocity,
        }
    )
