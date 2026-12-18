import numpy as np
import osqp

from dataclasses import dataclass

from scipy import sparse


class QPSolverError(RuntimeError):
    """QP 求解失败。"""
    pass


@dataclass
class QPSolution:

    x: np.ndarray

    status: str

    objective: float

    iterations: int

    solve_time: float

    max_constraint_violation: float


def solve_qp(
    P,
    q,
    A,
    lower,
    upper,
    eps_abs=1e-5,
    eps_rel=1e-5,
    polishing=True,
):
    """
    使用 OSQP 求解标准二次规划：

        min 0.5*x.T@P@x + q.T@x

        s.t. lower <= A@x <= upper
    """

    P = np.asarray(
        P,
        dtype=float
    )

    q = np.asarray(
        q,
        dtype=float
    ).reshape(-1)

    A = np.asarray(
        A,
        dtype=float
    )

    lower = np.asarray(
        lower,
        dtype=float
    ).reshape(-1)

    upper = np.asarray(
        upper,
        dtype=float
    ).reshape(-1)

    n = q.size

    if P.shape != (n, n):

        raise ValueError(
            "Invalid P shape"
        )

    if A.shape[1] != n:

        raise ValueError(
            "Invalid A shape"
        )

    if A.shape[0] != lower.size:

        raise ValueError(
            "Invalid lower bound shape"
        )

    if A.shape[0] != upper.size:

        raise ValueError(
            "Invalid upper bound shape"
        )

    if np.any(lower > upper):

        raise ValueError(
            "Lower bound exceeds upper bound"
        )

    # ======================================
    # 1. 保证 P 对称
    # ======================================

    P = 0.5 * (
        P + P.T
    )

    min_eigenvalue = np.min(
        np.linalg.eigvalsh(P)
    )

    if min_eigenvalue < -1e-8:

        raise ValueError(
            "P must be positive semidefinite"
        )

    # OSQP 只使用 P 的上三角部分
    P_sparse = sparse.triu(
        sparse.csc_matrix(P),
        format="csc"
    )

    A_sparse = sparse.csc_matrix(
        A
    )

    # ======================================
    # 2. 初始化求解器
    # ======================================

    solver = osqp.OSQP()

    solver.setup(

        P=P_sparse,

        q=q,

        A=A_sparse,

        l=lower,

        u=upper,

        verbose=False,

        eps_abs=eps_abs,

        eps_rel=eps_rel,

        max_iter=10000,

        polishing=polishing,

    )

    # ======================================
    # 3. 求解
    # ======================================

    # Handle unsuccessful statuses below, independently of OSQP's default.
    result = solver.solve(raise_error=False)

    status = str(
        result.info.status
    ).lower()

    if not status.startswith("solved"):

        raise QPSolverError(
            f"QP failed: {status}"
        )

    if result.x is None:

        raise QPSolverError(
            "QP returned no solution"
        )

    x = np.asarray(
        result.x,
        dtype=float
    )

    # ======================================
    # 4. 检查约束违反程度
    # ======================================

    Ax = A @ x

    lower_violation = np.zeros_like(
        Ax
    )

    upper_violation = np.zeros_like(
        Ax
    )

    lower_mask = np.isfinite(lower)

    upper_mask = np.isfinite(upper)

    lower_violation[lower_mask] = np.maximum(
        lower[lower_mask] - Ax[lower_mask],
        0.0
    )

    upper_violation[upper_mask] = np.maximum(
        Ax[upper_mask] - upper[upper_mask],
        0.0
    )

    max_violation = max(
        np.max(lower_violation),
        np.max(upper_violation)
    )

    if max_violation > 1e-4:

        raise QPSolverError(
            f"Constraint violation too large: {max_violation}"
        )

    return QPSolution(

        x=x,

        status=status,

        objective=float(
            result.info.obj_val
        ),

        iterations=int(
            result.info.iter
        ),

        solve_time=float(
            result.info.solve_time
        ),

        max_constraint_violation=float(
            max_violation
        ),

    )
