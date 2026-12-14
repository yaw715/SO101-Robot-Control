
import numpy as np

from so101.control.admittance import (
    Admittance3D
)


def create_controller(
    stiffness=None,
    max_velocity=0.04,
    max_displacement=0.08
):

    if stiffness is None:

        stiffness = [0.0, 0.0, 0.0]

    return Admittance3D(

        mass=[1.0, 1.0, 1.0],

        damping=[25.0, 25.0, 25.0],

        stiffness=stiffness,

        dt=0.01,

        x0=[0.0, 0.0, 0.0],

        force_deadband=0.15,

        force_filter_time=0.0,

        max_force=3.0,

        max_acceleration=0.5,

        max_velocity=max_velocity,

        max_displacement=max_displacement,

    )


def test_zero_force():

    controller = create_controller()

    for _ in range(100):

        x, xd, xdd, force = controller.step(
            np.zeros(3)
        )

    assert np.allclose(x, np.zeros(3))

    assert np.allclose(xd, np.zeros(3))


def test_force_direction():

    controller = create_controller()

    for _ in range(100):

        x, xd, xdd, force = controller.step(

            np.array([1.0, 0.0, 0.0])

        )

    assert x[0] > 0

    assert xd[0] > 0


def test_deadband():

    controller = create_controller()

    for _ in range(100):

        x, xd, xdd, force = controller.step(

            np.array([0.1, 0.0, 0.0])

        )

    assert np.allclose(x, 0.0)

    assert np.allclose(xd, 0.0)


def test_velocity_limit():

    controller = create_controller(
        max_velocity=0.02
    )

    for _ in range(1000):

        x, xd, xdd, force = controller.step(

            np.array([3.0, 0.0, 0.0])

        )

    assert np.linalg.norm(xd) <= 0.020001


def test_displacement_limit():

    controller = create_controller(
        max_displacement=0.03
    )

    for _ in range(3000):

        x, xd, xdd, force = controller.step(

            np.array([3.0, 0.0, 0.0])

        )

    assert np.linalg.norm(x) <= 0.030001


def test_stiffness_return():

    controller = create_controller(

        stiffness=[15.0, 15.0, 15.0]

    )

    # 施加外力
    for _ in range(100):

        controller.step(
            np.array([1.0, 0.0, 0.0])
        )

    initial_displacement = np.linalg.norm(
        controller.x - controller.x0
    )

    # 撤除外力
    for _ in range(1000):

        controller.step(
            np.zeros(3)
        )

    final_displacement = np.linalg.norm(
        controller.x - controller.x0
    )

    assert final_displacement < initial_displacement
