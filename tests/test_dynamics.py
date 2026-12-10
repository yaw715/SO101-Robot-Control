
import numpy as np
import pytest

from config.robot_config import URDF_PATH

from config.motion_limits import DEMO_Q_START

from so101.model.pinocchio_model import (
    SO101PinocchioModel
)

from so101.dynamics import (
    SO101Dynamics
)


@pytest.fixture(scope="module")
def dynamics():

    robot = SO101PinocchioModel(
        URDF_PATH
    )

    return SO101Dynamics(
        robot
    )


def test_mass_matrix_shape(dynamics):

    M = dynamics.mass_matrix(
        DEMO_Q_START
    )

    assert M.shape == (5, 5)


def test_mass_matrix_symmetric(dynamics):

    M = dynamics.mass_matrix(
        DEMO_Q_START
    )

    assert np.allclose(
        M,
        M.T,
        atol=1e-10
    )


def test_mass_matrix_positive_definite(dynamics):

    M = dynamics.mass_matrix(
        DEMO_Q_START
    )

    eigenvalues = np.linalg.eigvalsh(
        M
    )

    assert np.all(
        eigenvalues > 0
    )


def test_gravity_shape(dynamics):

    gravity = dynamics.gravity(
        DEMO_Q_START
    )

    assert gravity.shape == (5,)

    assert np.all(
        np.isfinite(gravity)
    )


def test_nonlinear_effects_at_zero_velocity(
    dynamics
):

    qd = np.zeros(5)

    gravity = dynamics.gravity(
        DEMO_Q_START
    )

    nle = dynamics.nonlinear_effects(
        DEMO_Q_START,
        qd
    )

    assert np.allclose(
        gravity,
        nle,
        atol=1e-8
    )


def test_inverse_dynamics_equation(dynamics):

    q = DEMO_Q_START.copy()

    qd = np.deg2rad([
        10, -5, 8, 3, -2
    ])

    qdd = np.deg2rad([
        5, 2, -3, 1, 0
    ])

    M = dynamics.mass_matrix(q)

    nle = dynamics.nonlinear_effects(
        q,
        qd
    )

    tau = dynamics.inverse_dynamics(
        q,
        qd,
        qdd
    )

    tau_expected = (
        M @ qdd + nle
    )

    assert np.allclose(
        tau,
        tau_expected,
        atol=1e-7,
        rtol=1e-7
    )
