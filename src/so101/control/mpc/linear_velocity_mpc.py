import time

from dataclasses import dataclass

import numpy as np
import osqp

from scipy import sparse


@dataclass
class MPCResult:

    qdot_command: np.ndarray

    qdot_sequence: np.ndarray

    predicted_q: np.ndarray

    objective: float

    solve_time: float

    wall_time: float

    iterations: int

    max_constraint_violation: float

    status: str


class LinearVelocityMPC:
    """
    基于关节速度输入的线性 MPC。

    预测模型：

        q(k+1) = q(k) + dt * qdot(k)

    优化变量：

        U = [qdot(0), ..., qdot(N-1)]

    目标：

        1. 关节位置跟踪
        2. 关节速度参考跟踪
        3. 关节速度变化平滑

    约束：

        1. 关节位置
        2. 关节速度
        3. 关节加速度
    """

    def __init__(
        self,

        horizon,

        dt,

        q_min,

        q_max,

        qdot_max,

        qddot_max,

        Q,

        R,

        S,

        Qf=None,

        joint_margin=0.0,

    ):

        self.N = int(horizon)

        self.dt = float(dt)

        self.q_min = np.asarray(
            q_min,
            dtype=float
        ).reshape(-1)

        self.q_max = np.asarray(
            q_max,
            dtype=float
        ).reshape(-1)

        self.n = self.q_min.size

        self.qdot_max = np.asarray(
            qdot_max,
            dtype=float
        ).reshape(self.n)

        self.qddot_max = np.asarray(
            qddot_max,
            dtype=float
        ).reshape(self.n)

        self.joint_margin = np.broadcast_to(
            np.asarray(
                joint_margin,
                dtype=float
            ),
            (self.n,)
        ).copy()

        if self.N < 1 or self.dt <= 0:

            raise ValueError(
                "Invalid horizon or sampling time"
            )

        if np.any(self.q_min >= self.q_max):

            raise ValueError(
                "Invalid joint position limits"
            )

        if np.any(
            self.q_min + self.joint_margin
            >= self.q_max - self.joint_margin
        ):

            raise ValueError(
                "Joint safety margin is too large"
            )

        if np.any(self.qdot_max <= 0):

            raise ValueError(
                "Invalid velocity limits"
            )

        if np.any(self.qddot_max <= 0):

            raise ValueError(
                "Invalid acceleration limits"
            )

        # ==========================================
        # 1. 权重矩阵
        # ==========================================

        self.Q = self._make_weight_matrix(
            Q,
            "Q"
        )

        self.R = self._make_weight_matrix(
            R,
            "R"
        )

        self.S = self._make_weight_matrix(
            S,
            "S"
        )

        self.Qf = (

            self.Q.copy()

            if Qf is None

            else self._make_weight_matrix(
                Qf,
                "Qf"
            )

        )

        # ==========================================
        # 2. 构造预测矩阵 G
        # ==========================================

        identity = np.eye(
            self.n
        )

        lower_triangular = np.tril(
            np.ones(
                (self.N, self.N)
            )
        )

        G = self.dt * np.kron(
            lower_triangular,
            identity
        )

        self.G = sparse.csc_matrix(
            G
        )

        # ==========================================
        # 3. 构造速度差分矩阵 D
        # ==========================================

        D = (

            np.kron(
                np.eye(self.N),
                identity
            )

            -

            np.kron(
                np.eye(
                    self.N,
                    k=-1
                ),
                identity
            )

        )

        self.D = sparse.csc_matrix(
            D
        )

        # ==========================================
        # 4. 构造权重矩阵
        # ==========================================

        Q_blocks = [

            self.Q

            for _ in range(
                self.N - 1
            )

        ] + [

            self.Qf

        ]

        Q_bar = sparse.block_diag(
            [sparse.csc_matrix(block) for block in Q_blocks],
            format="csc"
        )

        R_bar = sparse.kron(

            sparse.eye(self.N),

            sparse.csc_matrix(
                self.R
            ),

            format="csc"

        )

        S_bar = sparse.kron(

            sparse.eye(self.N),

            sparse.csc_matrix(
                self.S
            ),

            format="csc"

        )

        # ==========================================
        # 5. 构造 Hessian
        # ==========================================

        self._gt_q = self.G.T @ Q_bar
        self._r_bar = R_bar
        self._dt_s = self.D.T @ S_bar
        P = (

            self._gt_q
            @ self.G

            +

            R_bar

            +

            self._dt_s
            @ self.D

        )

        P = 0.5 * (
            P + P.T
        )

        self.P = sparse.triu(
            P,
            format="csc"
        )

        # ==========================================
        # 6. 构造约束矩阵
        # ==========================================

        n_variable = (
            self.N * self.n
        )

        identity_U = sparse.eye(
            n_variable,
            format="csc"
        )

        self.A = sparse.vstack(

            [

                identity_U,

                self.G,

                self.D,

            ],

            format="csc"

        )

        # ==========================================
        # 7. 初始化 OSQP
        # ==========================================

        self.solver = osqp.OSQP()

        self.solver.setup(

            P=self.P,

            q=np.zeros(
                n_variable
            ),

            A=self.A,

            l=np.full(
                self.A.shape[0],
                -np.inf
            ),

            u=np.full(
                self.A.shape[0],
                np.inf
            ),

            verbose=False,

            eps_abs=1e-5,

            eps_rel=1e-5,

            max_iter=10000,

            warm_starting=True,

            polishing=False,

        )

        self._previous_U = None

    def _make_weight_matrix(
        self,
        value,
        name
    ):

        value = np.asarray(
            value,
            dtype=float
        )

        if value.ndim == 0:

            matrix = (
                float(value)
                * np.eye(self.n)
            )

        elif value.ndim == 1:

            if value.size != self.n:

                raise ValueError(
                    f"Invalid {name} dimension"
                )

            matrix = np.diag(
                value
            )

        else:

            matrix = value.copy()

        if matrix.shape != (
            self.n,
            self.n
        ):

            raise ValueError(
                f"Invalid {name} shape"
            )

        matrix = 0.5 * (
            matrix + matrix.T
        )

        if np.min(
            np.linalg.eigvalsh(matrix)
        ) < -1e-9:

            raise ValueError(
                f"{name} must be positive semidefinite"
            )

        return matrix

    def solve(
        self,

        q_current,

        q_ref_horizon,

        qdot_ref_horizon,

        qdot_previous,

        *,
        command_position=None,
    ):

        start_time = time.perf_counter()

        N = self.N

        n = self.n

        # ==========================================
        # 1. 当前状态
        # ==========================================

        q0 = np.asarray(
            q_current,
            dtype=float
        ).reshape(n)

        qdot_previous = np.asarray(
            qdot_previous,
            dtype=float
        ).reshape(n)

        q_ref = np.asarray(
            q_ref_horizon,
            dtype=float
        )

        qdot_ref = np.asarray(
            qdot_ref_horizon,
            dtype=float
        )

        if q_ref.shape != (N, n):

            raise ValueError(
                "Invalid q_ref_horizon shape"
            )

        if qdot_ref.shape != (N, n):

            raise ValueError(
                "Invalid qdot_ref_horizon shape"
            )

        # ==========================================
        # 2. 预测位置的初始项
        # ==========================================

        q_bar = np.tile(
            q0,
            N
        )

        q_ref_vector = q_ref.reshape(
            -1
        )

        qdot_ref_vector = qdot_ref.reshape(
            -1
        )

        # ==========================================
        # 3. 速度差分的初始项
        # ==========================================

        b = np.concatenate(

            [

                qdot_previous,

                np.zeros(
                    (N - 1) * n
                )

            ]

        )

        # ==========================================
        # 4. 构造 QP 线性项
        # ==========================================

        linear = (
            self._gt_q @ (q_bar - q_ref_vector)
            - self._r_bar @ qdot_ref_vector
            - self._dt_s @ b
        )

        linear = np.asarray(
            linear
        ).reshape(-1)

        # ==========================================
        # 5. 速度约束
        # ==========================================

        velocity_limit = np.tile(
            self.qdot_max,
            N
        )

        # ==========================================
        # 6. 位置约束
        # ==========================================

        position_lower = np.tile(
            self.q_min + self.joint_margin,
            N
        ) - q_bar

        position_upper = np.tile(
            self.q_max - self.joint_margin,
            N
        ) - q_bar

        # 真机位置模式下，同一速度增量同时作用于预测位置和上次持位指令。
        if command_position is not None:
            command = np.asarray(command_position, dtype=float).reshape(n)
            if (not np.isfinite(command).all() or np.any(command < self.q_min)
                    or np.any(command > self.q_max)):
                raise ValueError("MPC 位置指令无效或越界")
            position_lower = np.maximum(position_lower, np.tile(
                self.q_min + self.joint_margin - command, N))
            position_upper = np.minimum(position_upper, np.tile(
                self.q_max - self.joint_margin - command, N))

        # ==========================================
        # 7. 加速度约束
        # ==========================================

        acceleration_limit = np.tile(
            self.qddot_max * self.dt,
            N
        )

        acceleration_lower = (
            b - acceleration_limit
        )

        acceleration_upper = (
            b + acceleration_limit
        )

        # ==========================================
        # 8. 合并约束
        # ==========================================

        lower = np.concatenate(

            [

                -velocity_limit,

                position_lower,

                acceleration_lower,

            ]

        )

        upper = np.concatenate(

            [

                velocity_limit,

                position_upper,

                acceleration_upper,

            ]

        )

        # ==========================================
        # 9. 更新 OSQP
        # ==========================================

        self.solver.update(

            q=linear,

            l=lower,

            u=upper

        )

        # ==========================================
        # 10. 热启动
        # ==========================================

        if self._previous_U is not None:

            previous = self._previous_U.reshape(
                N,
                n
            )

            shifted = np.vstack(

                [

                    previous[1:],

                    previous[-1:]

                ]

            )

            self.solver.warm_start(
                x=shifted.reshape(-1)
            )

        # ==========================================
        # 11. 求解
        # ==========================================

        result = self.solver.solve(raise_error=False)

        status = str(
            result.info.status
        ).lower()

        if not status.startswith("solved"):

            raise RuntimeError(
                f"MPC failed: {status}"
            )

        if result.x is None:

            raise RuntimeError(
                "MPC returned no solution"
            )

        U = np.asarray(
            result.x
        ).reshape(
            N,
            n
        )

        # ==========================================
        # 12. 约束检查
        # ==========================================

        Ax = self.A @ result.x

        violation = max(

            float(
                np.max(
                    np.maximum(
                        lower - Ax,
                        0.0
                    )
                )
            ),

            float(
                np.max(
                    np.maximum(
                        Ax - upper,
                        0.0
                    )
                )
            )

        )

        if violation > 1e-4:

            raise RuntimeError(
                f"Constraint violation: {violation}"
            )

        # ==========================================
        # 13. 预测未来关节位置
        # ==========================================

        predicted = (

            q_bar

            +

            self.G @ result.x

        )

        predicted = predicted.reshape(
            N,
            n
        )

        predicted_q = np.vstack(

            [

                q0,

                predicted

            ]

        )

        # ==========================================
        # 14. 保存本次控制序列
        # ==========================================

        self._previous_U = U.reshape(
            -1
        ).copy()

        wall_time = (
            time.perf_counter()
            - start_time
        )

        return MPCResult(

            qdot_command=U[0].copy(),

            qdot_sequence=U.copy(),

            predicted_q=predicted_q,

            objective=float(
                result.info.obj_val
            ),

            solve_time=float(
                result.info.solve_time
            ),

            wall_time=float(
                wall_time
            ),

            iterations=int(
                result.info.iter
            ),

            max_constraint_violation=violation,

            status=status,

        )
