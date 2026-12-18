"""Reproduce the derivations in docs/. No serial connection or GUI."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pinocchio as pin

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from config.robot_config import URDF_PATH, CAMERA_URDF_PATH
from so101.model.pinocchio_model import SO101PinocchioModel
from so101.dynamics import SO101Dynamics
from so101.planning import quintic_polynomial_trajectory
from so101.control.qp.velocity_qp import build_velocity_qp, solve_velocity_qp
from so101.control.mpc.linear_velocity_mpc import LinearVelocityMPC


def kinematics(robot, q):
    jac = robot.compute_position_jacobian(q)
    h = 1e-6
    def fk(a):
        return robot.forward_kinematics(a)["position"].copy()
    numeric = np.column_stack([(fk(q + d) - fk(q - d)) / (2*h) for d in h*np.eye(5)])
    np.testing.assert_allclose(jac, numeric, atol=1e-8, rtol=0)
    print("TCP [mm]", 1000*fk(q))
    print("J singular values [m/rad]", np.linalg.svd(jac, compute_uv=False))
    print("max |J - FD|", np.max(abs(jac - numeric)))
    for angle in (.1, 1., 10.):
        dq = np.eye(5)[2]*np.deg2rad(angle)
        print(f"J3 +{angle:g} deg, tangent error [mm]",
              1000*np.linalg.norm(fk(q+dq) - fk(q) - jac@dq))
    v = np.array([.1, -.2, .15, .07, -.1])
    force = np.array([1., 0., -2.])
    tau = jac.T@force
    np.testing.assert_allclose(force@(jac@v), tau@v, atol=1e-12)
    print("J.T F [N m]", tau, "power [W]", tau@v)


def dynamics(robot, q):
    dyn = SO101Dynamics(robot)
    mass = dyn.mass_matrix(q)
    gravity = dyn.gravity(q)
    v = np.array([.1, -.2, .15, .07, -.1])
    a = np.array([.3, .4, -.5, .2, .1])
    tau = dyn.inverse_dynamics(q, v, a)
    residual = tau - mass@a - dyn.nonlinear_effects(q, v)
    np.testing.assert_allclose(residual, 0., atol=1e-10)
    eigenvalues = np.linalg.eigvalsh(mass)
    if eigenvalues.min() <= 0:
        raise ValueError("Non-positive inertia")
    def potential(x):
        return pin.computePotentialEnergy(robot.model, robot.data, robot.make_configuration(x))
    h = 1e-6
    grad = np.array([(potential(q+d)-potential(q-d))/(2*h) for d in h*np.eye(5)])
    np.testing.assert_allclose(grad, gravity, atol=1e-8, rtol=0)
    print("eigenvalues of M [kg m^2]", eigenvalues)
    print("g [N m]", gravity)
    print("max |RNEA - Ma - h|", np.max(abs(residual)), "max |g - grad U|", np.max(abs(gravity-grad)))
    print("kinetic energy [J]", .5*v@mass@v)
    print("ideal offset at gain .6, Ks=16 [deg]", np.rad2deg(.6*gravity/16))


def timing(robot, q):
    goal = q + np.deg2rad([20, -15, 25, -20, 15])
    if np.any((goal < robot.lower_limits) | (goal > robot.upper_limits)):
        raise ValueError("Choose a starting pose with space for the demo displacement")
    dyn = SO101Dynamics(robot)
    data = []
    for duration in (2., 4.):
        path = quintic_polynomial_trajectory(q_start=q, q_goal=goal, duration=duration, dt=duration/200)
        dynamic = np.array([dyn.inverse_dynamics(p, v, a)-dyn.gravity(p)
                            for p, v, a in zip(path.q, path.qd, path.qdd, strict=True)])
        data.append(dynamic)
        print(f"T={duration:g}s: peak J1 speed [deg/s]", np.rad2deg(abs(path.qd[:, 0]).max()),
              "peak |tau-g| [N m]", np.max(abs(dynamic)))
    np.testing.assert_allclose(data[1], data[0]/4, atol=1e-9, rtol=1e-7)


def optimization(robot, q):
    dt = .02
    args = dict(q_min=robot.lower_limits, q_max=robot.upper_limits, dt=dt,
                qdot_max=np.full(5, .4), qddot_max=np.full(5, 1.))
    task = dict(**args, jacobian=robot.compute_position_jacobian(q),
                desired_velocity=np.array([.02, .01, 0.]), q=q,
                qdot_previous=np.zeros(5), joint_margin=0.)
    P, c, A, lo, hi = build_velocity_qp(**task)
    v, _ = solve_velocity_qp(**task, polishing=False)
    print("QP free optimum [rad/s]", np.linalg.solve(P, -c))
    print("QP constrained [rad/s]", v)
    if np.any((A@v < lo-1e-4) | (A@v > hi+1e-4)):
        raise ValueError("QP constraint violation")
    weights = np.diag([100., 100., 80., 50., 30.])
    for n in (1, 5, 20):
        ctrl = LinearVelocityMPC(**args, horizon=n, Q=weights, R=.05*np.eye(5),
                                 S=.2*np.eye(5), Qf=2*weights)
        # Smooth onset. The first interval has the same reference for every N.
        t = dt*np.arange(n+1)
        ref = q + (.02*(1-np.cos(4*t)))[:, None]*np.eye(5)[0]
        result = ctrl.solve(q, ref[1:], np.diff(ref, axis=0)/dt, np.zeros(5))
        rollout = q + dt*np.cumsum(result.qdot_sequence, axis=0)
        np.testing.assert_allclose(rollout, result.predicted_q[1:], atol=1e-10)
        print(f"N={n:2d}: first J1 [rad/s]", result.qdot_command[0],
              "max violation", result.max_constraint_violation)


def compliance(robot, q):
    jac = robot.compute_position_jacobian(q)
    mass = SO101Dynamics(robot).mass_matrix(q)
    mobility = jac @ np.linalg.solve(mass, jac.T)
    if np.linalg.matrix_rank(mobility) == 3:
        print("task inertia [kg]", np.linalg.inv(mobility))
    else:
        print("Singular task inertia at this pose")
    # Scalar X pulse with the deadband applied, no saturation or filter.
    for dt in (.001, .01, .06):
        z = v = 0.
        steps = round(2 / dt)
        for k in range(steps + round(2 / dt)):
            force = .85 if k < steps else 0.
            v += dt * (force - 25*v)
            z += dt * v
            if k == steps - 1:
                release = z
        print(f"dt={dt:g} s, pole={1-25*dt:g}, at release / final [mm]",
              1000*release, 1000*z)
        np.testing.assert_allclose(z, .85*steps*dt/25, atol=1e-10)


def rcm():
    from so101.control.rcm import cone_basis, geometry, linkage_spans, orbit_start, plan_cycle
    from so101.hardware.movej import MotionLimits

    robot = SO101PinocchioModel(CAMERA_URDF_PATH)
    limits = MotionLimits(*(np.full(5, np.deg2rad(x)) for x in (25, 50, 250)))
    for length in (0., 40.):
        start = orbit_start(robot, length)
        plan = plan_cycle(robot, start, robot.lower_limits, robot.upper_limits,
                          limits, cone_deg=6, tip_mm=length)
        initial = geometry(robot, start, plan.tip)[1]
        a, b, c = cone_basis(initial, np.deg2rad(plan.cone_deg))
        # Reconstruct the tip and tool direction from FK, independent of target angles.
        directions, errors = [], []
        for q in plan.q:
            pose = robot.forward_kinematics(q)
            d = pose["rotation"][:, 2].copy()
            directions.append(d)
            errors.append(np.linalg.norm(pose["position"] + plan.tip*d - plan.center))
        axes = np.asarray(directions)
        phase = np.unwrap(np.arctan2(axes @ c, axes @ b))
        turns = (phase[-1] - phase[0]) / (2*np.pi)
        np.testing.assert_allclose(axes @ a, np.cos(np.deg2rad(6)), atol=1e-8, rtol=0)
        np.testing.assert_allclose(turns, 1., atol=1e-8)
        np.testing.assert_allclose(errors, 0., atol=1e-8)
        elbow, wrist, travel = linkage_spans(robot, plan)
        print(f"tip={length:g} mm, turns={turns:g}, max error [m]", max(errors))
        print("elbow / wrist span [mm]", elbow, wrist, "joint spans [deg]", travel)


LABS = dict(kinematics=kinematics, dynamics=dynamics, timing=timing,
            compliance=compliance, optimization=optimization)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lab", choices=[*LABS, "rcm", "all"], default="all", nargs="?",
                        help="rcm always uses the camera model and its own orbit start")
    parser.add_argument("--deg", type=float, nargs=5, default=[0.]*5)
    parser.add_argument("--camera", action="store_true")
    args = parser.parse_args()
    if args.lab == "rcm":
        return rcm()
    robot = SO101PinocchioModel(CAMERA_URDF_PATH if args.camera else URDF_PATH)
    q = np.deg2rad(args.deg)
    if not np.isfinite(q).all() or np.any((q < robot.lower_limits) | (q > robot.upper_limits)):
        parser.error("Invalid pose")
    np.set_printoptions(precision=7)
    for name, lab in LABS.items():
        if args.lab in ("all", name):
            print(f"\n[{name}]")
            lab(robot, q)
    if args.lab == "all":
        print("\n[rcm]")
        rcm()


if __name__ == "__main__":
    main()
