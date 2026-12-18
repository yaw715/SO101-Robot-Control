"""Stage 16 · SO-101 五轴线性速度 MPC 工作台。启动不会连接串口。"""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from scripts.stage15_qp_velocity import BOX, PERIOD, MotionTracker
from scripts.stage15_qp_workbench import TrackingWorkbench, launch
from so101.control.mpc.linear_velocity_mpc import LinearVelocityMPC
from so101.hardware.position_loop import checked_target

HORIZON = 20


class MPCTracker(MotionTracker):
    label = "MPC"
    fixed_step = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        weights = np.diag([100., 100., 80., 50., 30.])
        self.mpc = LinearVelocityMPC(
            horizon=HORIZON, dt=PERIOD, q_min=self.lower, q_max=self.upper,
            qdot_max=self.vmax, qddot_max=self.amax, Q=weights, Qf=2 * weights,
            R=.05 * np.eye(5), S=.20 * np.eye(5), joint_margin=0.)
        self.offsets = PERIOD * np.arange(HORIZON + 1)

    def horizon(self, path, t):
        # Interpolate across segment boundaries. Beyond the final knot, hold
        # the last configuration with zero velocity for the remaining horizon.
        times = t + self.offsets
        poses = np.column_stack([np.interp(times, path.t, col) for col in path.q.T])
        return poses, np.diff(poses, axis=0) / PERIOD

    def step(self, q, t, dt, path):
        if path is None or dt != PERIOD or not np.isfinite(q).all():
            raise ValueError("MPC 需要有效关节反馈、规划轨迹和固定采样周期")
        poses, rates = self.horizon(path, t)
        delta = self.position(poses[0]) - self.position(q)
        if np.any(abs(delta) > BOX):
            raise RuntimeError("实测末端超出 MPC 参考窗口 ±30 mm")
        jac = self.robot.compute_position_jacobian(q)
        sigma = np.linalg.svd(jac, compute_uv=False)[-1]
        if not np.isfinite(sigma) or sigma <= .01:
            raise RuntimeError(f"接近奇异位形，最小奇异值 {sigma:.5f}")
        result = self.mpc.solve(
            q_current=q, q_ref_horizon=poses[1:], qdot_ref_horizon=rates,
            qdot_previous=self.velocity, command_position=self.command)
        v = result.qdot_command
        if (result.status != "solved" or not np.isfinite(result.predicted_q).all()
                or not np.isfinite(v).all() or np.any(abs(v) > self.vmax + 1e-4)
                or np.any(abs(v - self.velocity) > self.amax * dt + 1e-4)):
            raise RuntimeError(f"MPC 解异常或超限 · {result.status}")
        # Only commit the first increment. Bound solver roundoff at a joint stop.
        command = self.command + dt * v
        if np.any((command < self.lower - 1e-4) | (command > self.upper + 1e-4)):
            raise RuntimeError("MPC 指令超过关节限位")
        command = np.clip(command, self.lower, self.upper)
        raw = (checked_target(self.config, self.lower, self.upper, q, command)
               if self.config else command.copy())
        self.velocity = (command - self.command) / dt
        self.command = command
        return raw, np.linalg.norm(delta) * 1000, sigma


class MPCWorkbench(TrackingWorkbench):
    title = "SO-101   /   Stage 16   ·   Linear MPC"
    tracker_type = MPCTracker

    def __init__(self):
        super().__init__()
        self.status.setText(
            f"线性 MPC · 预测 {HORIZON} 步 / {PERIOD * HORIZON:.2f} s · "
            "与 Stage 11、15 共享点位，保存和清除同步生效。")
        self.point_panel.setToolTip("Stage 11、15、16 共用五个点位")


if __name__ == "__main__":
    sys.exit(launch(MPCWorkbench))
