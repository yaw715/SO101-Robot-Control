"""Stage 15 workbench. Reuse the Stage 11 editor, never its motion executor."""
from pathlib import Path
import sys
from threading import Thread
import time

import numpy as np
from PySide6.QtWidgets import QApplication

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from scripts.stage11_motion_workbench import MotionWorkbench, DEMO_LIMITS
from scripts.stage15_qp_velocity import (
    MotionReference, Tracker, run, PERIOD, CAMERA_URDF_PATH, SO101PinocchioModel,
    SO101MotionPlanner, describe_servos,
)


class TrackingWorkbench(MotionWorkbench):
    """Shared point editor and worker lifecycle for feedback controllers."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle(self.title)
        self.planner = SO101MotionPlanner(SO101PinocchioModel(CAMERA_URDF_PATH))
        self.mode.setText(f"{self.tracker_type.label} 就绪")
        self.status.setText("选择 MoveJ 或 MoveL 生成期望轨迹。与 Stage 11 共享五个点位，覆盖或清除同步生效。")
        if self.config:
            self.hint.setText("真机从实测角度重新规划，预演通过后自动使能并执行。停止后保持最后目标。")
        self.point_panel.setToolTip("与 Stage 11 共享五个点位，覆盖和清除会同步生效。")
        self.update_execution_labels()

    def update_execution_labels(self):
        prefix = "连续 " if self.sequence.isChecked() else ""
        self.sim.setText(prefix + f"{self.tracker_type.label} 仿真")
        self.real.setText(prefix + f"{self.tracker_type.label} 真机执行")

    def simulate(self):
        if self.worker is not None:
            self.cancel.set()
            return
        self.cancel.clear()
        self.busy("sim")
        self.mode.setText("生成参考轨迹")
        self.view.pose(self.start)
        self.worker = Thread(target=self.sim_loop, args=(
            self.start.copy(), self.targets(), self.motion_method()))
        self.worker.start()

    def sim_loop(self, start, targets, method):
        def check_stop():
            if self.cancel.is_set():
                raise RuntimeError("仿真已停止")

        try:
            robot = SO101PinocchioModel(CAMERA_URDF_PATH)
            limits = self.config.limits if self.config else DEMO_LIMITS
            lower, upper = robot.lower_limits, robot.upper_limits
            path = MotionReference(robot, start, targets, method, limits, lower, upper, check_stop)
            tracker = self.tracker_type(robot, None, lower, upper, start, None, limits=limits)
            q = start
            begin = time.monotonic()
            for t in np.arange(0, path.duration, PERIOD):
                check_stop()
                q, error, _ = tracker.step(q, t, PERIOD, path)
                self.events.put(("simulation", (q, t, path.duration, error, path.segment(t))))
                self.cancel.wait(max(0., begin + t + PERIOD - time.monotonic()))
            error = np.linalg.norm(tracker.position(q) - tracker.position(path.q[-1])) * 1000
            message = f"仿真完成 · 末端偏差 {error:.2f} mm"
        except Exception as exc:
            message = str(exc)
        self.events.put(("sim_done", message))

    def run_bus(self, port, read_only, targets, method):
        if read_only:
            return super().run_bus(port, True, targets, method)

        def feedback(q, fraction, number):
            self.events.put(("segment", number))
            self.events.put(("pose", (q, fraction)))

        try:
            import serial
            robot = SO101PinocchioModel(CAMERA_URDF_PATH)
            self.events.put(("planning", None))
            with serial.Serial(port, 1_000_000, timeout=.1, write_timeout=.1) as bus:
                bus.reset_input_buffer()
                describe_servos(bus, self.config)
                message = run(bus, self.config, robot, None, True, motion=(targets, method),
                              cancel=self.cancel, feedback=feedback, tracker_type=self.tracker_type)
        except Exception as exc:
            message = f"{self.tracker_type.label} 中止 · {exc}"
        self.events.put(("finish", message))

    def handle_event(self, kind, value):
        if kind == "simulation":
            q, t, duration, error, number = value
            self.view.pose(q, trace=True)
            self.mode.setText(f"{self.tracker_type.label} 仿真 → 点位 {number}" if number else f"{self.tracker_type.label} 仿真")
            self.status.setText(f"{t:.2f} / {duration:.2f} s    ·    XYZ 跟踪误差 {error:.2f} mm")
            self.progress.setValue(round(100 * t / duration))
        elif kind == "sim_done":
            super().handle_event("finish", value)
            self.mode.setText(f"{self.tracker_type.label} 就绪")
            if value.startswith("仿真完成"):
                self.progress.setValue(100)
        elif kind == "planning":
            self.view.trail.clear()
            self.mode.setText("真机预演")
            self.status.setText(f"正在检查完整 {self.tracker_type.label} 轨迹，预演通过后自动执行。")
        elif kind == "segment":
            self.mode.setText(f"{self.tracker_type.label} 真机 → 点位 {value}" if value else f"{self.tracker_type.label} 真机执行")
        else:
            if kind == "pose":
                self.status.setText("显示实测反馈，停止后保持最后目标。")
            super().handle_event(kind, value)


class QPWorkbench(TrackingWorkbench):
    title = "SO-101   /   Stage 15   ·   Velocity QP"
    tracker_type = Tracker


def launch(window_type=QPWorkbench):
    app = QApplication.instance() or QApplication(sys.argv)
    window = window_type()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(launch())
