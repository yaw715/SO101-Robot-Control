"""Fixed-tip RCM for SO-101. SI units internally. The tool points along local +Z."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import brentq


@dataclass(frozen=True)
class RCMPlan:
    q: np.ndarray
    center: np.ndarray
    angles: np.ndarray
    period: float
    tip: float
    cone_deg: float


def geometry(robot, q, tip):
    pose = robot.forward_kinematics(q)
    axis = pose["rotation"][:, 2].copy()
    point = pose["position"] + tip * axis
    x, y, z = axis
    radius = np.hypot(x, y)
    if radius < .1:
        raise ValueError("工具轴接近竖直，Yaw 不确定，请更换起始姿态")
    # Pitch positive upwards. Yaw positive from base X towards Y.
    angles = np.array([np.arctan2(z, radius), np.arctan2(y, x)])
    j = robot.compute_jacobian(q)
    da = np.cross(j[3:].T, axis).T
    jp = j[:3] + tip * da
    ja = np.vstack((da[2] / radius, (x * da[1] - y * da[0]) / radius**2))
    return point, angles, jp, ja


def tip_position(robot, q, tip):
    pose = robot.forward_kinematics(q)
    return pose["position"] + tip * pose["rotation"][:, 2]


def orbit_start(robot, tip_mm=0.):
    """Simulation seed only. Put the tip on the J1 axis in the arm plane."""
    q = np.deg2rad([0., -80., -15., 0., 0.])
    axis_x = robot.get_frame_pose(q, "shoulder_pan")["position"][0]

    def radial_offset(wrist):
        q[3] = wrist
        return tip_position(robot, q, tip_mm / 1000)[0] - axis_x

    q[3] = brentq(radial_offset, np.deg2rad(5), np.deg2rad(65))
    return q


def linkage_spans(robot, plan):
    """Approximate spatial diameters in mm, plus joint peak-to-peak angles."""
    subset = plan.q[np.linspace(0, len(plan.q)-1, 121, dtype=int)]
    def diameter(frame):
        pts = np.array([robot.get_frame_pose(q, frame)["position"] for q in subset])
        return 1000 * np.max(np.linalg.norm(pts[:, None] - pts, axis=2))
    return diameter("elbow_flex"), diameter("wrist_flex"), np.rad2deg(np.ptp(plan.q, axis=0))


def solve_pose(robot, seed, tip, center, angles, lower, upper):
    q = seed.copy()
    for _ in range(12):
        point, actual, jp, ja = geometry(robot, q, tip)
        delta = (angles - actual + np.pi) % (2 * np.pi) - np.pi
        if np.linalg.norm(point - center) < 1e-8 and np.max(abs(delta)) < 1e-8:
            return q
        # First correct translation. Use only the positional null space for orientation.
        u, s, vt = np.linalg.svd(jp)
        if s[-1] < .005:
            raise ValueError("固定点雅可比接近奇异，请调整肘部姿态")
        correction = vt[:3].T @ ((u.T @ (center - point)) / s)
        null = vt[3:].T
        rotation = ja @ null
        if np.linalg.svd(rotation, compute_uv=False)[-1] < 1e-4:
            raise ValueError("固定点下无法独立调整 Pitch 和 Yaw，请更换起始姿态")
        dq = correction + null @ np.linalg.solve(rotation, delta - ja @ correction)
        q = q + dq / max(1., np.max(abs(dq)) / .05)
        if np.any((q < lower) | (q > upper)):
            raise ValueError("J%d 将超限，请减小圆锥半角" % (1 + np.argmax((q < lower) | (q > upper))))
    raise ValueError("无法同时保持固定点和目标方向，请减小圆锥半角")


def cone_basis(initial, half_angle):
    """Tilt the cone center so the current axis is already on its rim."""
    pitch, yaw = initial
    mid = pitch + half_angle
    radial = np.array([np.cos(yaw), np.sin(yaw), 0.])
    up = np.array([0., 0., 1.])
    axis = np.cos(mid)*radial + np.sin(mid)*up
    first = np.sin(mid)*radial - np.cos(mid)*up
    second = np.cross(axis, first)
    return axis, first, second


def cone_angles(initial, phase, half_angle):
    axis, first, second = cone_basis(initial, half_angle)
    directions = np.cos(half_angle)*axis + np.sin(half_angle)*(
        np.cos(phase)[:, None]*first + np.sin(phase)[:, None]*second)
    x, y, z = directions.T
    return np.column_stack((np.arctan2(z, np.hypot(x, y)), np.arctan2(y, x)))


def plan_cycle(robot, start, lower, upper, limits, *, cone_deg=.6,
               seconds=10., tip_mm=0., cancel=None):
    if not 0 < cone_deg <= 10 or not 2 <= seconds <= 60 or not 0 <= tip_mm <= 200:
        raise ValueError("检查圆锥半角、周期和工具长度")
    if np.any((start < lower) | (start > upper)):
        raise ValueError("起始姿态超出关节限位")
    tip = tip_mm * .001
    center, initial, _, _ = geometry(robot, start, tip)
    # Smooth periodic phase has zero speed and acceleration at both ends.
    n = max(500, int(np.ceil(seconds / .02)))
    phase = np.linspace(0, 2*np.pi, n + 1)
    phase -= np.sin(phase)
    angles = cone_angles(initial, phase, np.deg2rad(cone_deg))
    poses = [start.copy()]
    for target in angles[1:]:
        if cancel:
            cancel()
        poses.append(solve_pose(robot, poses[-1], tip, center, target, lower, upper))
    if np.max(abs(poses[-1] - start)) > 1e-5:
        raise ValueError("周期未闭合，拒绝执行")
    poses[-1] = start.copy()
    q = np.asarray(poses)
    # Scale time uniformly to satisfy the configured rates, including the cycle seam.
    v = np.diff(q, axis=0) * n
    a = (v - np.roll(v, 1, axis=0)) * n
    vmax = np.minimum(limits.velocity, np.deg2rad(25))
    amax = np.minimum(limits.acceleration, np.deg2rad(60))
    period = max(seconds, np.max(abs(v) / vmax), np.sqrt(np.max(abs(a) / amax)))
    if period > 60:
        raise ValueError("限速后周期超过 60 秒，请减小圆锥半角")
    return RCMPlan(q, center, angles, period, tip, cone_deg)
