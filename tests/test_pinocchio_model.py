
from pathlib import Path
import sys

import numpy as np
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))


from config.robot_config import URDF_PATH

from so101.model.pinocchio_model import (
    SO101PinocchioModel
)


@pytest.fixture(scope="module")
def robot():

    return SO101PinocchioModel(URDF_PATH)


def test_model_dimensions(robot):

    assert robot.model.nq == 6

    assert robot.model.nv == 6

    assert len(robot.arm_joint_ids) == 5


def test_forward_kinematics(robot):

    q = np.deg2rad([
        10, -20, 30, -15, 10
    ])

    result = robot.forward_kinematics(q)

    assert result["position"].shape == (3,)

    assert result["rotation"].shape == (3, 3)

    assert result["homogeneous"].shape == (4, 4)

    assert np.all(np.isfinite(result["position"]))


def test_rotation_matrix(robot):

    q = np.deg2rad([
        10, -20, 30, -15, 10
    ])

    R = robot.forward_kinematics(q)["rotation"]

    assert np.allclose(
        R.T @ R,
        np.eye(3),
        atol=1e-8
    )

    assert np.isclose(
        np.linalg.det(R),
        1.0,
        atol=1e-8
    )


def test_jacobian_shape(robot):

    q = np.deg2rad([
        10, -20, 30, -15, 10
    ])

    J = robot.compute_jacobian(q)

    assert J.shape == (6, 5)


def test_jacobian_finite_difference(robot):

    q = np.deg2rad([
        10, -20, 30, -15, 10
    ])

    J = robot.compute_position_jacobian(q)

    epsilon = 1e-6

    J_fd = np.zeros((3, 5))

    for i in range(5):

        dq = np.zeros(5)

        dq[i] = epsilon

        p_plus = robot.forward_kinematics(
            q + dq
        )["position"]

        p_minus = robot.forward_kinematics(
            q - dq
        )["position"]

        J_fd[:, i] = (
            p_plus - p_minus
        ) / (2 * epsilon)

    assert np.allclose(
        J,
        J_fd,
        atol=1e-5,
        rtol=1e-4
    )


def test_position_inverse_kinematics(robot):

    q_goal = np.deg2rad([
        15, -30, 40, -20, 10
    ])

    target = robot.forward_kinematics(
        q_goal
    )["position"]

    q_init = q_goal + np.deg2rad([
        2, -2, 2, -1, 1
    ])

    result = robot.inverse_kinematics_position(
        target,
        q_init
    )

    assert result["success"]

    assert result["error"] < 1e-4

    assert result["q"].shape == (5,)


def test_joint_limits(robot):

    lower, upper = robot.get_joint_limits()

    assert lower.shape == (5,)

    assert upper.shape == (5,)

    assert np.all(lower < upper)
