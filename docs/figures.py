"""Rebuild the README plots from the local planners. No viewer or serial I/O."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from config import motion_limits as demo
from config.robot_config import CAMERA_URDF_PATH
from so101.control.qp.velocity_qp import desired_cartesian_trajectory
from so101.control.rcm import orbit_start, plan_cycle
from so101.hardware.movej import MotionLimits
from so101.model.pinocchio_model import SO101PinocchioModel
from so101.planning import cubic_polynomial_trajectory, quintic_polynomial_trajectory


def main():
    navy, aqua, gold, grey = "#0b1829", "#5ee3d3", "#ffca44", "#b9cde3"
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), facecolor=navy)
    fig.subplots_adjust(left=.055, right=.975, top=.75, bottom=.19, wspace=.32)
    for ax, title, unit in zip(axes, ["Joint velocity", "XY reference", "Fixed-tip motion"],
                               ["J1  /  deg/s", "Y  /  mm", "Z  /  mm"]):
        ax.set_facecolor(navy)
        ax.set_title(title, loc="left", color="white", size=15, weight="bold", pad=18)
        ax.set_ylabel(unit, color=grey)
        ax.tick_params(colors=grey, length=0, labelsize=9, pad=6)
        ax.grid(color="#263950", lw=.7)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_visible(False)
    for i, ax in zip([3, 9, 17], axes):
        ax.text(0, 1.28, f"STAGE   {i:02}", color=gold, transform=ax.transAxes,
                weight="bold", size=9)
    a, b, c = axes
    for method, label, color in [(cubic_polynomial_trajectory, "Cubic", gold),
                                  (quintic_polynomial_trajectory, "Quintic", aqua)]:
        tr = method(q_start=demo.DEMO_Q_START, q_goal=demo.DEMO_Q_GOAL,
                    duration=demo.POLYNOMIAL_DURATION, dt=demo.DEMO_DT)
        a.plot(tr.t, np.rad2deg(tr.qd[:, 0]), color=color, lw=2.3, label=label)
    a.set_xlabel("Time  /  s", color=grey)
    a.set_ylim(bottom=0, top=25)
    xy = np.array([desired_cartesian_trajectory(t, np.zeros(3))[0]
                   for t in np.linspace(0, 10, 501)]) * 1000
    b.plot(*xy[:, :2].T, color=aqua, lw=2.3)
    b.scatter(*xy[0, :2], color=gold, s=40, zorder=3)
    b.set_xlabel("X  /  mm", color=grey)
    b.set_aspect("equal", adjustable="datalim")
    robot = SO101PinocchioModel(CAMERA_URDF_PATH)
    limits = MotionLimits(*(np.full(5, np.deg2rad(x)) for x in (25, 50, 250)))
    plan = plan_cycle(robot, orbit_start(robot), robot.lower_limits, robot.upper_limits,
                      limits, cone_deg=6)
    for frame, label, color in [("elbow_flex", "Elbow", gold), ("wrist_flex", "Wrist", aqua)]:
        pts = np.array([robot.get_frame_pose(q, frame)["position"] for q in plan.q])
        y, z = ((pts - pts[0]) * 1000).T[1:]
        c.plot(y, z, color=color, label=label, lw=2.3)
    c.set_xlabel("Y  /  mm   ·   relative to start", color=grey)
    c.margins(y=.23)
    for ax in (a, c):
        ax.legend(loc="upper center", ncol=2, frameon=False, labelcolor=grey, fontsize=9)
    fig.savefig(ROOT / "assets/readme/experiments.png", dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    main()
