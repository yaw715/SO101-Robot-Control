
import numpy as np


def encoder_to_joint_position(
    encoder_counts,
    reference_counts,
    reference_q,
    encoder_signs,
    counts_per_revolution=4096,
):
    """
    将 SO101 舵机编码器计数转换为 Pinocchio 关节角度。

    参数：
        encoder_counts:
            当前五个关节的编码器位置。

        reference_counts:
            参考姿态的编码器位置。

        reference_q:
            参考姿态的 Pinocchio 关节角度，rad。

        encoder_signs:
            五个关节的方向，+1 或 -1。

    返回：
        q:
            Pinocchio 关节角度，rad。
    """

    encoder_counts = np.asarray(
        encoder_counts,
        dtype=float
    )

    reference_counts = np.asarray(
        reference_counts,
        dtype=float
    )

    reference_q = np.asarray(
        reference_q,
        dtype=float
    )

    encoder_signs = np.asarray(
        encoder_signs,
        dtype=float
    )

    if not (
        encoder_counts.shape == (5,)
        and reference_counts.shape == (5,)
        and reference_q.shape == (5,)
        and encoder_signs.shape == (5,)
    ):

        raise ValueError(
            "All input vectors must have shape (5,)"
        )

    if not np.all(
        np.isin(encoder_signs, [-1.0, 1.0])
    ):

        raise ValueError(
            "encoder_signs must contain only -1 or +1"
        )

    # 处理单圈编码器回绕
    delta_counts = (
        encoder_counts - reference_counts + counts_per_revolution / 2
    ) % counts_per_revolution - counts_per_revolution / 2

    delta_q = (
        encoder_signs
        * delta_counts
        * 2.0
        * np.pi
        / counts_per_revolution
    )

    q = reference_q + delta_q

    return q
