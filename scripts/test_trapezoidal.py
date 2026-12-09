import numpy as np

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT / "src"))

from so101.planning.trapezoidal import (
    trapezoidal_trajectory,
)


def main():

    q_start = np.zeros(5)

    q_goal = np.deg2rad([
        20, -15, 25, -20, 15
    ])

    # 示例运动限制
    velocity_limits = np.deg2rad([
        45, 45, 60, 60, 60
    ])

    acceleration_limits = np.deg2rad([
        90, 90, 120, 120, 120
    ])

    trajectory = trapezoidal_trajectory(
        q_start=q_start,
        q_goal=q_goal,
        velocity_limits=velocity_limits,
        acceleration_limits=acceleration_limits,
        dt=0.01,
    )

    print("Profile type:")
    print(trajectory.metadata["profile_type"])

    print("\nDuration:")
    print(trajectory.duration)

    print("\nStart position:")
    print(trajectory.q[0])

    print("\nEnd position:")
    print(trajectory.q[-1])

    print("\nMaximum velocity:")
    print(np.rad2deg(
        np.max(np.abs(trajectory.qd), axis=0)
    ))

    print("\nMaximum acceleration:")
    print(np.rad2deg(
        np.max(np.abs(trajectory.qdd), axis=0)
    ))


if __name__ == "__main__":
    main()