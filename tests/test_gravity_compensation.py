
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


def test_gravity_shape(dynamics):

    tau_g = dynamics.gravity_compensation_torque(
        DEMO_Q_START
    )

    assert tau_g.shape == (5,)

    assert np.all(
        np.isfinite(tau_g)
    )


def test_gravity_equals_rnea(dynamics):

    tau_gravity = dynamics.gravity(
        DEMO_Q_START
    )

    tau_rnea = dynamics.gravity_from_rnea(
        DEMO_Q_START
    )

    assert np.allclose(
        tau_gravity,
        tau_rnea,
        atol=1e-8,
        rtol=1e-8
    )


def test_gravity_equals_nle_at_zero_velocity(
    dynamics
):

    qd = np.zeros(5)

    tau_gravity = dynamics.gravity(
        DEMO_Q_START
    )

    nle = dynamics.nonlinear_effects(
        DEMO_Q_START,
        qd
    )

    assert np.allclose(
        tau_gravity,
        nle,
        atol=1e-8,
        rtol=1e-8
    )


def test_gravity_is_finite_for_multiple_poses(
    dynamics
):

    configurations = [

        DEMO_Q_START,

        DEMO_Q_START + np.deg2rad([
            0, 5, -5, 0, 0
        ]),

        DEMO_Q_START + np.deg2rad([
            0, -5, 5, 0, 0
        ]),

    ]

    for q in configurations:

        tau_g = dynamics.gravity(q)

        assert np.all(
            np.isfinite(tau_g)
        )


def test_gravity_changes_with_configuration(
    dynamics
):

    q1 = DEMO_Q_START.copy()

    q2 = (
        DEMO_Q_START
        + np.deg2rad([
            0, 5, -5, 0, 0
        ])
    )

    tau1 = dynamics.gravity(q1)

    tau2 = dynamics.gravity(q2)

    assert not np.allclose(
        tau1,
        tau2,
        atol=1e-8
    )
