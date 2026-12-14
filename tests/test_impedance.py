import numpy as np

from so101.control.impedance import (
    CartesianImpedance3D
)


def test_zero_error():

    controller = CartesianImpedance3D(

        stiffness=[100, 100, 100],

        damping=[10, 10, 10],

    )

    force = controller.compute_force(

        x=np.zeros(3),

        xd=np.zeros(3),

        x_ref=np.zeros(3),

    )

    assert np.allclose(
        force,
        np.zeros(3)
    )


def test_spring_force_direction():

    controller = CartesianImpedance3D(

        stiffness=[100, 100, 100],

        damping=[0, 0, 0],

    )

    force = controller.compute_force(

        x=np.array([0.01, 0, 0]),

        xd=np.zeros(3),

        x_ref=np.zeros(3),

    )

    assert force[0] < 0

    assert np.isclose(
        force[0],
        -1.0
    )


def test_spring_force_magnitude():

    controller = CartesianImpedance3D(

        stiffness=[100, 100, 100],

        damping=[0, 0, 0],

    )

    force = controller.compute_force(

        x=np.array([0.02, 0, 0]),

        xd=np.zeros(3),

        x_ref=np.zeros(3),

    )

    assert np.isclose(
        abs(force[0]),
        2.0
    )


def test_damping_force_direction():

    controller = CartesianImpedance3D(

        stiffness=[100, 100, 100],

        damping=[10, 10, 10],

    )

    force = controller.compute_force(

        x=np.zeros(3),

        xd=np.array([0.1, 0, 0]),

        x_ref=np.zeros(3),

    )

    assert force[0] < 0

    assert np.isclose(
        force[0],
        -1.0
    )


def test_force_limit():

    controller = CartesianImpedance3D(

        stiffness=[1000, 1000, 1000],

        damping=[100, 100, 100],

        max_force=5.0,

    )

    force = controller.compute_force(

        x=np.array([0.1, 0, 0]),

        xd=np.zeros(3),

        x_ref=np.zeros(3),

    )

    assert np.linalg.norm(force) <= 5.000001

def test_jacobian_transpose_power():

    rng = np.random.default_rng(42)

    J = rng.normal(
        size=(3, 5)
    )

    qd = rng.normal(
        size=5
    )

    force = rng.normal(
        size=3
    )

    tau = J.T @ force

    xd = J @ qd

    joint_power = tau @ qd

    cartesian_power = force @ xd

    assert np.isclose(
        joint_power,
        cartesian_power,
        atol=1e-10
    )