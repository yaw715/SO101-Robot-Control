import numpy as np

from so101.control.qp.velocity_qp import (
    solve_velocity_qp
)


def make_basic_args():

    return {

        "jacobian": np.eye(2),

        "desired_velocity": np.array([
            1.0,
            0.0
        ]),

        "q": np.zeros(2),

        "qdot_previous": np.zeros(2),

        "dt": 0.01,

        "q_min": np.array([
            -1.0,
            -1.0
        ]),

        "q_max": np.array([
            1.0,
            1.0
        ]),

        "qdot_max": np.array([
            0.2,
            0.2
        ]),

        "qddot_max": np.array([
            10.0,
            10.0
        ]),

        "joint_margin": 0.0,

        "posture_weight": 0.0,

        "smoothing_weight": 0.0,

    }


def test_velocity_limit():

    args = make_basic_args()

    qdot, result = solve_velocity_qp(
        **args
    )

    assert qdot[0] <= 0.2001

    assert qdot[0] >= -0.2001

    assert result.status.startswith(
        "solved"
    )


def test_position_limit():

    args = make_basic_args()

    args["q"] = np.array([
        0.99,
        0.0
    ])

    args["q_max"] = np.array([
        1.0,
        1.0
    ])

    args["desired_velocity"] = np.array([
        1.0,
        0.0
    ])

    args["dt"] = 0.1

    args["qdot_max"] = np.array([
        1.0,
        1.0
    ])

    qdot, _ = solve_velocity_qp(
        **args
    )

    assert qdot[0] <= 0.1001


def test_acceleration_limit():

    args = make_basic_args()

    args["qddot_max"] = np.array([
        0.5,
        0.5
    ])

    args["dt"] = 0.1

    qdot, _ = solve_velocity_qp(
        **args
    )

    assert np.all(
        np.abs(qdot)
        <= 0.0501
    )


def test_workspace_limit():

    args = make_basic_args()

    args["jacobian"] = np.eye(2)

    args["x"] = np.array([
        0.0,
        0.0
    ])

    args["workspace_min"] = np.array([
        -0.1,
        -0.1
    ])

    args["workspace_max"] = np.array([
        0.1,
        0.1
    ])

    args["desired_velocity"] = np.array([
        10.0,
        0.0
    ])

    args["dt"] = 0.1

    qdot, _ = solve_velocity_qp(
        **args
    )

    assert qdot[0] <= 1.001