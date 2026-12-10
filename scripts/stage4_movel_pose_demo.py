
from pathlib import Path
import sys

import numpy as np
import matplotlib.pyplot as plt
import pinocchio as pin


PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))


from config.robot_config import URDF_PATH

from config.motion_limits import (
    DEMO_VELOCITY_LIMITS,
    DEMO_ACCELERATION_LIMITS,
    DEMO_JERK_LIMITS,
)

from so101.model.pinocchio_model import (
    SO101PinocchioModel
)

from so101.motion import (
    SO101MotionPlanner
)


def plot_full_pose_path(robot, trajectory):

    start_position = trajectory.metadata[
        "start_position"
    ]

    target_position = trajectory.metadata[
        "target_position"
    ]

    start_rotation = trajectory.metadata[
        "start_rotation"
    ]

    target_rotation = trajectory.metadata[
        "target_rotation"
    ]

    # 重新构造理想路径
    desired_positions = np.linspace(
        start_position,
        target_position,
        100
    )

    rotation_delta = pin.log3(
        start_rotation.T @ target_rotation
    )

    desired_rotations = np.array([

        start_rotation
        @ pin.exp3(s * rotation_delta)

        for s in np.linspace(0.0, 1.0, 100)

    ])

    actual_positions = []

    for q in trajectory.q:

        pose = robot.forward_kinematics(q)

        actual_positions.append(
            pose["position"]
        )

    actual_positions = np.asarray(
        actual_positions
    )

    # ==============================================
    # 三维位置路径
    # ==============================================

    fig = plt.figure(figsize=(10, 8))

    ax = fig.add_subplot(
        111,
        projection="3d"
    )

    ax.plot(
        desired_positions[:, 0],
        desired_positions[:, 1],
        desired_positions[:, 2],
        "--",
        label="Desired Position Path"
    )

    ax.plot(
        actual_positions[:, 0],
        actual_positions[:, 1],
        actual_positions[:, 2],
        label="Actual Position Path"
    )

    ax.scatter(
        *start_position,
        marker="o",
        label="Start"
    )

    ax.scatter(
        *target_position,
        marker="x",
        label="Target"
    )

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")

    ax.set_title("Full Pose MoveL")

    ax.legend()

    plt.show()

    # ==============================================
    # 位置、姿态误差随时间变化
    # ==============================================

    position_errors = []

    orientation_errors = []

    for i, q in enumerate(trajectory.q):

        pose = robot.forward_kinematics(q)

        desired_position = (
            trajectory.metadata["start_position"]
            + (trajectory.t[i] / trajectory.duration)
            * (
                trajectory.metadata["target_position"]
                - trajectory.metadata["start_position"]
            )
        )

        position_errors.append(
            np.linalg.norm(
                pose["position"] - desired_position
            )
        )

        desired_rotation = (
            start_rotation
            @ pin.exp3(
                np.linspace(0.0, 1.0, len(trajectory.t))[i]
                * rotation_delta
            )
        )

        orientation_errors.append(
            np.linalg.norm(
                pin.log3(
                    desired_rotation @ pose["rotation"].T
                )
            )
        )

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(11, 7),
        sharex=True
    )

    axes[0].plot(
        trajectory.t,
        np.asarray(position_errors) * 1000
    )

    axes[0].set_ylabel("Position Error (mm)")
    axes[0].grid(True)

    axes[1].plot(
        trajectory.t,
        np.rad2deg(orientation_errors)
    )

    axes[1].set_ylabel("Orientation Error (deg)")
    axes[1].set_xlabel("Time (s)")
    axes[1].grid(True)

    plt.tight_layout()
    plt.show()


def main():

    robot = SO101PinocchioModel(
        URDF_PATH
    )

    planner = SO101MotionPlanner(
        robot
    )

    q_start = np.deg2rad([
        0,
        -20,
        40,
        -20,
        0,
    ])

    q_goal_hint = np.deg2rad([
        5,
        -22,
        43,
        -21,
        3,
    ])

    # 目标完整位姿
    target_pose = robot.forward_kinematics(
        q_goal_hint
    )

    target_position = target_pose["position"]

    target_rotation = target_pose["rotation"]

    print("Start position:")

    print(robot.forward_kinematics(
        q_start
    )["position"])

    print("\nTarget position:")

    print(target_position)

    print("\nTarget rotation:")

    print(target_rotation)

    # ==============================================
    # 执行完整位姿 MoveL
    # ==============================================

    try:

        trajectory = planner.movel_pose(

            q_start=q_start,

            target_position=target_position,

            target_rotation=target_rotation,

            dt=0.01,

            cartesian_velocity_limit=0.03,

            cartesian_acceleration_limit=0.10,

            cartesian_jerk_limit=1.0,

            angular_velocity_limit=0.5,

            angular_acceleration_limit=1.0,

            angular_jerk_limit=5.0,

            joint_velocity_limits=DEMO_VELOCITY_LIMITS,

            joint_acceleration_limits=DEMO_ACCELERATION_LIMITS,

            joint_jerk_limits=DEMO_JERK_LIMITS,

            num_path_points=101,

        )

    except RuntimeError as error:

        print("\nFull Pose MoveL was rejected:")

        print(error)

        print(
            "\nThis may be a genuine 5-DOF reachability "
            "limitation, not necessarily a software bug."
        )

        return

    # ==============================================
    # 输出报告
    # ==============================================

    print("\n========== Full Pose MoveL ==========")

    print("Duration:", trajectory.duration)

    print("Position error (mm):")

    print(
        trajectory.metadata["max_cartesian_error"] * 1000
    )

    print("Orientation error (deg):")

    print(
        np.rad2deg(
            trajectory.metadata["max_orientation_error"]
        )
    )

    print("Time scale:")

    print(
        trajectory.metadata["time_scale"]
    )

    print("Velocity ratio:")

    print(
        trajectory.metadata["velocity_ratio"]
    )

    print("Acceleration ratio:")

    print(
        trajectory.metadata["acceleration_ratio"]
    )

    print("Jerk ratio:")

    print(
        trajectory.metadata["jerk_ratio"]
    )

    print("=====================================")

    plot_full_pose_path(
        robot,
        trajectory
    )


if __name__ == "__main__":
    main()
