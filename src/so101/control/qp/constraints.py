import numpy as np


def sphere_obstacle_constraint(
    position,
    jacobian,
    obstacle_center,
    obstacle_radius,
    safe_distance,
    dt,
):
    """
    构造末端与球形障碍物之间的速度级避障约束。

    返回：

        A_extra
        lower
        upper
        current_distance

    约束形式：

        lower <= A_extra @ qdot <= upper
    """

    position = np.asarray(
        position,
        dtype=float
    )

    J = np.asarray(
        jacobian,
        dtype=float
    )

    center = np.asarray(
        obstacle_center,
        dtype=float
    )

    delta = (
        position - center
    )

    center_distance = np.linalg.norm(
        delta
    )

    if center_distance < 1e-9:

        raise RuntimeError(
            "End effector is at obstacle center"
        )

    current_distance = (
        center_distance
        - obstacle_radius
    )

    if current_distance <= 0:

        raise RuntimeError(
            "Collision or penetration detected"
        )

    normal = (
        delta / center_distance
    )

    distance_gradient = (
        normal @ J
    )

    lower_bound = (
        safe_distance
        - current_distance
    ) / dt

    A_extra = distance_gradient.reshape(
        1,
        -1
    )

    lower = np.array([
        lower_bound
    ])

    upper = np.array([
        np.inf
    ])

    return (
        A_extra,
        lower,
        upper,
        current_distance
    )