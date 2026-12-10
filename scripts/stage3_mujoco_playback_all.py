"""交互式 SO-101 关节轨迹回放。"""

from pathlib import Path
import sys
import time
import tkinter as tk
from tkinter import ttk

import mujoco
import mujoco.viewer
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT_ROOT / "src"), str(PROJECT_ROOT)]

from config import motion_limits as limits
from config.robot_config import ARM_JOINT_NAMES, MJCF_PATH
from scripts.stage3_mujoco_playback import get_joint_qpos_addresses
from so101.planning import (
    cubic_polynomial_trajectory,
    quintic_polynomial_trajectory,
    s_curve_trajectory,
    trapezoidal_trajectory,
)

PLANNERS = {
    "S 曲线": s_curve_trajectory,
    "梯形速度": trapezoidal_trajectory,
    "三次多项式": cubic_polynomial_trajectory,
    "五次多项式": quintic_polynomial_trajectory,
}


def plan(name, start, goal):
    planner = PLANNERS[name]
    if planner in (cubic_polynomial_trajectory, quintic_polynomial_trajectory):
        return planner(start, goal, duration=limits.POLYNOMIAL_DURATION, dt=limits.DEMO_DT)
    options = dict(velocity_limits=limits.DEMO_VELOCITY_LIMITS,
                   acceleration_limits=limits.DEMO_ACCELERATION_LIMITS)
    if planner is s_curve_trajectory:
        options["jerk_limits"] = limits.DEMO_JERK_LIMITS
    return planner(start, goal, dt=limits.DEMO_DT, **options)


def main():
    model = mujoco.MjModel.from_xml_path(str(MJCF_PATH))
    data = mujoco.MjData(model)
    addresses = get_joint_qpos_addresses(model)
    data.qpos[addresses] = limits.DEMO_Q_START
    mujoco.mj_forward(model, data)

    root = tk.Tk()
    root.title("SO-101 轨迹回放")
    panel = ttk.Frame(root, padding=12)
    panel.pack(fill="both", expand=True)
    panel.columnconfigure(1, weight=1)
    method = tk.StringVar(value="S 曲线")
    ttk.Label(panel, text="规划方式").grid(row=0, column=0, sticky="w")
    ttk.Combobox(panel, textvariable=method, values=list(PLANNERS),
                 state="readonly").grid(row=0, column=1, sticky="ew")
    targets = []
    for row, (name, default) in enumerate(zip(ARM_JOINT_NAMES, limits.DEMO_Q_GOAL), 1):
        low, high = np.rad2deg(model.joint(name).range)
        ttk.Label(panel, text=f"{name} (°)").grid(row=row, column=0, sticky="w")
        slider = tk.Scale(panel, from_=np.ceil(low * 10) / 10,
                          to=np.floor(high * 10) / 10, resolution=0.1,
                          orient="horizontal", length=320)
        slider.set(np.rad2deg(default))
        slider.grid(row=row, column=1, sticky="ew")
        targets.append(slider)

    status = tk.StringVar(value="调整目标角度后，点击执行")
    trajectory = None
    started = 0.0
    with mujoco.viewer.launch_passive(model, data) as viewer:
        def execute():
            nonlocal trajectory, started
            start = data.qpos[addresses].copy()
            goal = np.deg2rad([slider.get() for slider in targets])
            if np.allclose(start, goal, rtol=0, atol=1e-10):
                trajectory = None
                status.set("已在目标位置")
                return
            trajectory = plan(method.get(), start, goal)
            started = time.perf_counter()
            status.set(f"正在执行{method.get()}，时长 {trajectory.duration:.2f} 秒")

        def reset():
            nonlocal trajectory
            trajectory = None
            with viewer.lock():
                mujoco.mj_resetData(model, data)
                data.qpos[addresses] = limits.DEMO_Q_START
                mujoco.mj_forward(model, data)
            status.set("已复位，可再次执行当前目标")

        def refresh():
            nonlocal trajectory
            if not viewer.is_running():
                root.destroy()
                return
            if trajectory is not None:
                elapsed = time.perf_counter() - started
                with viewer.lock():
                    data.qpos[addresses] = [
                        np.interp(elapsed, trajectory.t, positions)
                        for positions in trajectory.q.T
                    ]
                    mujoco.mj_forward(model, data)
                if elapsed >= trajectory.duration:
                    trajectory = None
                    status.set("已到达目标位置")
            viewer.sync()
            root.after(10, refresh)

        row = len(targets) + 1
        ttk.Button(panel, text="执行", command=execute).grid(row=row, column=0, pady=8)
        ttk.Button(panel, text="复位", command=reset).grid(row=row, column=1, pady=8)
        ttk.Label(panel, textvariable=status).grid(row=row + 1, columnspan=2, sticky="w")
        root.after(0, refresh)
        root.mainloop()


if __name__ == "__main__":
    main()
