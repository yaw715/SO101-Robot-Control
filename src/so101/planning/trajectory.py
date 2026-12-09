
from dataclasses import dataclass, field

import numpy as np


@dataclass
class JointTrajectory:
    """
    统一的关节轨迹数据结构。

    所有轨迹规划算法都返回这个对象。

    属性：
        t:    时间序列，shape=(N,)
        q:    关节位置，shape=(N, dof)
        qd:   关节速度，shape=(N, dof)
        qdd:  关节加速度，shape=(N, dof)
        qddd: 关节加加速度，shape=(N, dof)

    特殊情况：
        对于理想梯形速度曲线，切换点的
        jerk 理论上是冲激，因此 qddd=None。
    """

    t: np.ndarray

    q: np.ndarray

    qd: np.ndarray

    qdd: np.ndarray

    qddd: np.ndarray | None

    method: str

    metadata: dict = field(default_factory=dict)

    @property
    def duration(self):
        """轨迹总时间。"""
        return float(self.t[-1])

    @property
    def dof(self):
        """机械臂自由度。"""
        return self.q.shape[1]


def as_joint_vector(values, name):
    """
    将输入转换成一维关节向量。
    """

    values = np.asarray(
        values,
        dtype=float
    )

    # 允许单关节标量输入
    if values.ndim == 0:
        values = values.reshape(1)

    if values.ndim != 1:
        raise ValueError(
            f"{name} must be a 1D array"
        )

    if values.size == 0:
        raise ValueError(
            f"{name} cannot be empty"
        )

    if not np.all(np.isfinite(values)):
        raise ValueError(
            f"{name} contains invalid values"
        )

    return values.copy()


def expand_joint_limit(limit, dof, name):
    """
    将运动限制扩展成每个关节对应的数组。

    可以输入：
        标量：所有关节使用相同限制。
        一维数组：每个关节使用独立限制。
    """

    limit = np.asarray(
        limit,
        dtype=float
    )

    if limit.ndim == 0:

        limit = np.full(
            dof,
            float(limit)
        )

    if limit.shape != (dof,):
        raise ValueError(
            f"{name} must be a scalar or shape ({dof},)"
        )

    if not np.all(np.isfinite(limit)):
        raise ValueError(
            f"{name} contains invalid values"
        )

    if np.any(limit <= 0):
        raise ValueError(
            f"{name} must be positive"
        )

    return limit.copy()


def make_time_samples(duration, dt):
    """
    生成时间采样序列。

    保证：
        1. 从 0 开始。
        2. 包含最终时刻 duration。
        3. 相邻采样间隔不超过 dt。
    """

    duration = float(duration)

    dt = float(dt)

    if not np.isfinite(duration) or duration <= 0:
        raise ValueError(
            "duration must be positive"
        )

    if not np.isfinite(dt) or dt <= 0:
        raise ValueError(
            "dt must be positive"
        )

    t = np.arange(
        0.0,
        duration,
        dt
    )

    # 确保最终时刻被包含
    if (
        t.size == 0
        or abs(t[-1] - duration) > 1e-12
    ):

        t = np.append(
            t,
            duration
        )

    else:

        t[-1] = duration

    return t
