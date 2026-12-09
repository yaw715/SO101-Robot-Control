import numpy as np

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT / "src"))

from so101.planning.polynomial import (
    cubic_polynomial_trajectory,
    quintic_polynomial_trajectory,
)


def main():

    q_start = np.deg2rad([
        0, 0, 0, 0, 0
    ])

    q_goal = np.deg2rad([
        20, -15, 25, -20, 15
    ])

    duration = 2.0

    dt = 0.01

    # ==========================================
    # 三次多项式
    # ==========================================

    cubic = cubic_polynomial_trajectory(
        q_start,
        q_goal,
        duration,
        dt
    )

    print("========== Cubic ==========")

    print("Start position:")
    print(cubic.q[0])

    print("End position:")
    print(cubic.q[-1])

    print("Start velocity:")
    print(cubic.qd[0])

    print("End velocity:")
    print(cubic.qd[-1])

    # ==========================================
    # 五次多项式
    # ==========================================

    quintic = quintic_polynomial_trajectory(
        q_start,
        q_goal,
        duration,
        dt
    )

    print("\n========== Quintic ==========")

    print("Start position:")
    print(quintic.q[0])

    print("End position:")
    print(quintic.q[-1])

    print("Start velocity:")
    print(quintic.qd[0])

    print("End velocity:")
    print(quintic.qd[-1])

    print("Start acceleration:")
    print(quintic.qdd[0])

    print("End acceleration:")
    print(quintic.qdd[-1])


if __name__ == "__main__":
    main()