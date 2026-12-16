import numpy as np


def quintic_joint_reference(
    t,
    q_start,
    q_goal,
    duration
):
    """
    五次多项式关节参考轨迹。

    返回：

        q_ref
        qdot_ref
    """

    q_start = np.asarray(
        q_start,
        dtype=float
    )

    q_goal = np.asarray(
        q_goal,
        dtype=float
    )

    if duration <= 0:

        raise ValueError(
            "Duration must be positive"
        )

    tau = np.clip(
        t / duration,
        0.0,
        1.0
    )

    s = (
        10 * tau**3
        - 15 * tau**4
        + 6 * tau**5
    )

    sd = (

        30 * tau**2

        - 60 * tau**3

        + 30 * tau**4

    ) / duration

    q_ref = (
        q_start
        + s * (q_goal - q_start)
    )

    qdot_ref = (
        sd * (q_goal - q_start)
    )

    return (
        q_ref,
        qdot_ref
    )


def make_mpc_reference(
    current_time,
    q_start,
    q_goal,
    duration,
    dt,
    horizon
):
    """
    生成 MPC 未来 N 个周期的参考轨迹。
    """

    q_ref = np.zeros(
        (horizon, len(q_start))
    )

    qdot_ref = np.zeros_like(
        q_ref
    )

    for k in range(horizon):

        future_time = (
            current_time
            + k * dt
        )

        next_time = (
            current_time
            + (k + 1) * dt
        )

        q_ref[k], _ = quintic_joint_reference(

            next_time,

            q_start,

            q_goal,

            duration

        )

        _, qdot_ref[k] = quintic_joint_reference(

            future_time,

            q_start,

            q_goal,

            duration

        )

    return (
        q_ref,
        qdot_ref
    )