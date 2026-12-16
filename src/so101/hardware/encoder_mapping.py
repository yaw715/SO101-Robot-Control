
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


def joint_position_to_encoder(q, reference_counts, reference_q, encoder_signs,
                              counts_per_revolution=4096):
    """将五轴关节角或整条轨迹转为单圈目标计数，禁止跨零回绕。"""
    q = np.asarray(q, dtype=float)
    counts = np.asarray(reference_counts, dtype=float)
    angles = np.asarray(reference_q, dtype=float)
    signs = np.asarray(encoder_signs, dtype=float)
    if q.shape[-1:] != (5,) or any(v.shape != (5,) for v in (counts, angles, signs)):
        raise ValueError("Expected five arm joints")
    if not np.all(np.isin(signs, [-1, 1])) or counts_per_revolution <= 0:
        raise ValueError("Invalid encoder direction or resolution")
    delta = (q - angles) * signs * counts_per_revolution / (2 * np.pi)
    raw = np.rint(counts + delta)
    if not np.all((raw >= 0) & (raw < counts_per_revolution)):
        raise ValueError("目标超出单圈编码器范围，请检查标定和关节角度")
    if np.any(np.abs(raw - counts) >= counts_per_revolution / 2):
        raise ValueError("相对参考位置达到半圈，无法唯一反解，请重新选择参考位")
    return raw.astype(int)
