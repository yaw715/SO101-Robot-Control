"""Stage 17 · SO-101 fixed tool-tip RCM. No serial traffic until explicitly requested."""
from dataclasses import replace
from pathlib import Path
from queue import Queue
import sys
from threading import Event, Thread
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from config.robot_config import CAMERA_URDF_PATH
from so101.control.rcm import cone_basis, geometry, linkage_spans, orbit_start, plan_cycle, tip_position
from so101.hardware.movej import ArmConfig, PERIOD, execute_motion, open_bus
from so101.motion import SO101MotionPlanner
from so101.hardware.position_loop import (
    checked_target, describe_servos, enable_at_rest, prepare_position, snapshot,
)
from so101.hardware.sts3215 import write_goals
from so101.model.pinocchio_model import SO101PinocchioModel

CONFIG = ROOT / "config/local/movej.json"
APPROACH_TOLERANCE_DEG = 0.5


def move_to_start(bus, config, robot, tip_mm, cancel, emit):
    """Independent free-space MoveJ. Never start the RCM cycle implicitly."""
    goal = orbit_start(robot, tip_mm)
    tolerance = min(config.goal_tolerance, np.deg2rad(APPROACH_TOLERANCE_DEG))
    approach_config = replace(config, goal_tolerance=tolerance)

    def feedback(q, fraction):
        emit("approach", (q.copy(), fraction))

    return execute_motion(bus, approach_config, SO101MotionPlanner(robot), goal, "s_curve",
                          cancel, confirm=None, feedback=feedback, skip_reached=True)


def samples(plan):
    count = int(np.ceil(plan.period / PERIOD))
    grid = np.linspace(0., 1., len(plan.q))
    t = np.linspace(0., 1., count + 1)
    return np.column_stack([np.interp(t, grid, col) for col in plan.q.T])


def execute(port, config, robot, options, cycles, active, check_stop, emit):
    lower, upper, start, states, expected = prepare_position(port, config, robot)
    bias = config.decode(expected) - start
    plan = plan_cycle(robot, start, lower, upper, config.limits, cancel=check_stop, **options)
    path = samples(plan)
    # Check every quantized target and predicted TCP before changing enable state.
    peak = 0.
    for q in path:
        check_stop()
        raw = checked_target(config, lower, upper, q, q + bias)
        predicted = config.decode(raw) - bias
        if np.any((predicted < lower) | (predicted > upper)):
            raise RuntimeError("量化后预计关节位置越界")
        peak = max(peak, np.linalg.norm(tip_position(robot, predicted, plan.tip) - plan.center))
    if peak > .001:
        raise RuntimeError(f"量化预测偏差 {peak*1000:.2f} mm 超过 1 mm")
    emit("plan", (plan, (len(path)-1) * PERIOD, peak))
    if not active:
        return f"只读预演完成 · 预计量化偏差峰值 {peak*1000:.2f} mm"
    spans = np.ptp(plan.q, axis=0)
    if spans[4] > np.max(spans[:4]):
        raise RuntimeError("当前起点以 J5 腕转为主，未下发运动。请参考推荐起姿调整后重新预演")

    lo, hi, q, after, goals = prepare_position(port, config, robot)
    if (not np.array_equal(lo, lower) or not np.array_equal(hi, upper)
            or not np.array_equal(expected, goals) or np.max(abs(q-start)) > np.deg2rad(.15)
            or [s.enabled for s in states] != [s.enabled for s in after]):
        raise RuntimeError("预演期间起点或舵机状态变化，请托稳后重试")
    check_stop()
    enable_at_rest(port, config, lower, upper, q, after, expected)
    peak = 0.
    correction = np.zeros(5)
    last_command = config.decode(expected)
    velocity = np.zeros(5)
    max_v = np.minimum(config.limits.velocity, np.deg2rad(25))
    max_dv = np.minimum(config.limits.acceleration, np.deg2rad(60)) * PERIOD
    total = cycles * (len(path)-1)
    last = time.perf_counter()
    # One accepted frame advances one sample. Never skip ahead after a delayed read.
    for i in range(total + 26):
        check_stop()
        time.sleep(max(0., last + PERIOD - time.perf_counter()))
        q, _ = snapshot(port, config, lower, upper, expected)
        now = time.perf_counter()
        if now - last > .04:
            raise RuntimeError("RCM 反馈周期超过 40 ms")
        point, _, jp, _ = geometry(robot, q, plan.tip)
        error = plan.center - point
        drift = np.linalg.norm(error)
        peak = max(peak, drift)
        emit("pose", (q, min(i/total, 1.), drift))
        if not np.isfinite(drift):
            raise RuntimeError("RCM 固定点反馈无效")
        if i == total + 25:
            break
        # Bounded, damped position correction on top of the nominal IK path.
        adjustment = jp.T @ np.linalg.solve(jp @ jp.T + .01**2 * np.eye(3), error)
        correction += np.clip(.15 * (adjustment - correction),
                              -np.deg2rad(.02), np.deg2rad(.02))
        correction = np.clip(correction, -np.deg2rad(.4), np.deg2rad(.4))
        index = (i % (len(path)-1)) + 1 if i < total else -1
        requested = path[index] + bias + correction
        desired = np.clip((requested - last_command) / PERIOD, -max_v, max_v)
        velocity += np.clip(desired - velocity, -max_dv, max_dv)
        target = last_command + velocity * PERIOD
        if np.any((target < lower) | (target > upper)):
            raise RuntimeError("RCM 修正指令超出关节限位")
        last_command = target
        raw = checked_target(config, lower, upper, q, target)
        check_stop()
        if time.perf_counter() - last > .04:
            raise RuntimeError("RCM 指令过期")
        if not np.array_equal(raw, expected):
            write_goals(port, config.ids, raw)
            expected = raw
        last = now
    return f"真机完成 · 反馈估算偏差峰值 {peak*1000:.2f} mm · 保持最后目标"


def main():
    import mujoco
    from PySide6.QtCore import QPointF, QTimer, Qt
    from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap, QPolygonF
    from PySide6.QtWidgets import (
        QApplication, QWidget, QHBoxLayout, QVBoxLayout, QFormLayout, QLabel,
        QDoubleSpinBox, QSpinBox, QPushButton, QProgressBar,
    )
    from scripts.stage11_motion_workbench import ArmView, DEMO_LIMITS

    class DirectionPlot(QWidget):
        """Projection of the measured tool axis onto the cone's cross section."""
        def __init__(self):
            super().__init__()
            self.setFixedSize(320, 142)
            self.points = QPolygonF()

        def reset(self, initial, angle):
            self.points.clear()
            _, first, second = cone_basis(initial, angle)
            self.projection = np.array([second, -first]) / np.sin(angle)
            self.update()

        def append(self, axis):
            x, y = self.projection @ axis
            self.points.append(QPointF(72 + 54*x, 71 + 54*y))
            self.update()

        def paintEvent(self, event):
            p = QPainter(self)
            p.setRenderHint(QPainter.Antialiasing)
            p.setPen(QPen(QColor("#38516d"), 1))
            p.drawLine(8, 71, 136, 71)
            p.drawLine(72, 7, 72, 135)
            p.setPen(QPen(QColor("#ffcf64"), 1.5, Qt.DashLine))
            p.drawEllipse(QPointF(72, 71), 54, 54)
            p.drawText(153, 68, "虚线 · 目标圆周")
            p.setPen(QColor("#e9f0fa"))
            p.drawText(153, 39, "工具轴方向投影")
            p.setPen(QPen(QColor("#56ded0"), 2))
            p.drawText(153, 97, "青色 · 当前轨迹")
            p.setClipRect(0, 0, 144, 142)
            if self.points.size():
                p.drawPolyline(self.points)
                p.setBrush(QColor("#56ded0"))
                p.drawEllipse(self.points.last(), 3.5, 3.5)
            p.end()

    class PivotView(ArmView):
        """Draw the fixed target and the actual tool axis in the same world frame."""
        pivot = None
        tip = 0.

        def __init__(self):
            super().__init__()
            self.robot = SO101PinocchioModel(CAMERA_URDF_PATH)
            self.traces = {"elbow_flex": [], "wrist_flex": []}

        def track_links(self, q):
            for name, trace in self.traces.items():
                p = self.robot.get_frame_pose(q, name)["position"]
                if not trace or np.linalg.norm(p - trace[-1]) >= .001:
                    trace.append(p)
                    del trace[:-180]

        def draw(self):
            if not self.dirty:
                return
            self.renderer.update_scene(self.data, camera=self.camera)
            scene = self.renderer.scene

            def marker(kind, point, radius, color):
                geom = scene.geoms[scene.ngeom]
                mujoco.mjv_initGeom(geom, kind, np.full(3, radius), point,
                                   np.eye(3).ravel(), np.asarray(color, dtype=np.float32))
                scene.ngeom += 1
                return geom

            # MuJoCo gripperframe and URDF gripper_frame_link use different local axes.
            pose = self.robot.forward_kinematics(self.data.qpos[self.addresses])
            axis = pose["rotation"][:, 2]
            point = pose["position"] + self.tip * axis
            if scene.ngeom + 3 <= scene.maxgeom:
                if self.pivot is not None:
                    marker(mujoco.mjtGeom.mjGEOM_SPHERE, self.pivot, .006, [1., .64, .05, .55])
                capsule = mujoco.mjtGeom.mjGEOM_CAPSULE
                line = marker(capsule, point, .0015, [.05, .94, .86, 1.])
                mujoco.mjv_connector(line, capsule, .0015, pose["position"] - .055 * axis, point)
                marker(mujoco.mjtGeom.mjGEOM_SPHERE, point, .0025, [.05, .94, .86, 1.])
            for trace, color in zip(self.traces.values(), ([.9,.4,1.,1.], [.3,.6,1.,1.])):
                for a, b in zip(trace, trace[1:]):
                    if scene.ngeom >= scene.maxgeom:
                        break
                    kind = mujoco.mjtGeom.mjGEOM_CAPSULE
                    segment = marker(kind, a, .001, color)
                    mujoco.mjv_connector(segment, kind, .001, a, b)
            frame = self.renderer.render()
            height, width = frame.shape[:2]
            image = QImage(frame.data, width, height, frame.strides[0], QImage.Format_RGB888)
            self.setPixmap(QPixmap.fromImage(image).scaled(self.size(), Qt.KeepAspectRatio,
                                                           Qt.SmoothTransformation))
            self.dirty = False

    class Workbench(QWidget):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("SO-101   /   Stage 17   ·   Fixed-tip RCM")
            self.resize(1100, 710)
            self.setStyleSheet("""
                QWidget {background:#0c1624;color:#e9f0fa;font:10pt 'Microsoft YaHei UI'}
                QLabel#title {font:bold 17pt 'Segoe UI';color:#56ded0}
                QLabel#metric {color:#ffcf64;font:bold 11pt 'Microsoft YaHei UI'}
                QPushButton,QSpinBox,QDoubleSpinBox {background:#203650;border:1px solid #38516d;
                    border-radius:6px;padding:7px}
                QPushButton:hover {border-color:#56ded0}
                QPushButton#real {background:#ffcf64;color:#182538}
                QPushButton:disabled,QPushButton#real:disabled {color:#71879e;background:#152539}
                QProgressBar {border:0;background:#203650;max-height:6px}
                QProgressBar::chunk {background:#56ded0}
            """)
            layout = QHBoxLayout(self)
            left, right = QVBoxLayout(), QVBoxLayout()
            layout.addLayout(left, 1)
            layout.addLayout(right)
            left.addWidget(QLabel("SO-101    /    RCM    ·    17", objectName="title"))
            self.view = PivotView()
            left.addWidget(self.view, 1)
            left.addWidget(QLabel("金色 · 固定点     青色 · 工具轴与尖端     紫色 · 肘部     蓝色 · 腕部"))
            self.recommend = QLabel()
            self.linkage = QLabel("等待轨迹预演")
            left.addWidget(self.recommend)
            left.addWidget(self.linkage)
            self.center = QLabel("固定点取启动时的工具尖端")
            self.error_label = QLabel("等待预演", objectName="metric")
            self.progress = QProgressBar()
            self.progress.setTextVisible(False)
            self.status = QLabel("仿真从推荐起姿开始。真机仅从当前姿态开始，不自动移至推荐起姿。")
            self.status.setWordWrap(True)
            for w in (self.center, self.error_label, self.progress, self.status):
                left.addWidget(w)
            right.addWidget(QLabel("尖端固定 · 工具轴绕圆锥旋转", objectName="metric"))
            form = QFormLayout()
            right.addLayout(form)
            self.boxes = {}
            for key, label, low, high, value, step in [
                ("cone_deg", "圆锥半角 (°)", .05, 10, 6., .05),
                ("seconds", "最短周期 (s)", 2, 60, 10, 1),
                ("tip_mm", "工具 +Z 延伸 (mm)", 0, 200, 0, 1),
                ("cycles", "循环次数", 1, 10, 1, 1),
            ]:
                box = QSpinBox() if key == "cycles" else QDoubleSpinBox()
                box.setRange(low, high)
                box.setSingleStep(step)
                box.setValue(value)
                form.addRow(label, box)
                self.boxes[key] = box
            self.plot = DirectionPlot()
            right.addWidget(self.plot)
            self.boxes["tip_mm"].setToolTip("从 gripper_frame_link 原点沿夹爪自身 +Z 量到工具尖端。"
                                            "改变此值会重新计算推荐起姿，不会驱动舵机。")
            note = QLabel("工具 +Z 沿夹爪指向工具尖端，填 0 固定夹爪坐标系原点。"
                          "移至起姿会直接驱动真机，途中尖端自由移动。请清空路径并准备独立断电。"
                          "RCM 偏差仅显示与修正，停止后可能保持最后目标。")
            note.setWordWrap(True)
            note.setFixedWidth(320)
            right.addWidget(note)
            right.addStretch()
            self.buttons = {}
            for key, label in [("demo", "仅仿真 · 推荐起姿绕圈"),
                               ("read", "读取真机位置"), ("sim", "RCM 仿真"),
                               ("approach", f"真机 · 移至推荐起姿（MoveJ ≤ {APPROACH_TOLERANCE_DEG:g}°）"),
                               ("preview", "真机只读预演"), ("real", "真机 · 执行 RCM"), ("stop", "停止")]:
                button = QPushButton(label, objectName=key)
                button.clicked.connect(lambda checked=False, k=key: self.begin(k))
                self.buttons[key] = button
                right.addWidget(button)
            self.buttons["stop"].setEnabled(False)
            self.synced = False
            self.start = orbit_start(self.view.robot)
            self.boxes["tip_mm"].valueChanged.connect(self.update_tip)
            self.update_tip(0.)
            self.worker = None
            self.events = Queue()
            self.cancel = Event()
            self.closing = False
            self.timer = QTimer(self)
            self.timer.timeout.connect(self.tick)
            self.timer.start(16)

        def update_tip(self, length):
            seed = orbit_start(self.view.robot, length)
            self.recommend.setText("推荐起姿 J1–J5 (°)    " + "   /   ".join(
                f"{v:.2f}" for v in np.rad2deg(seed)))
            if not self.synced:
                self.start = seed
                self.view.pose(seed)
            self.view.tip = length / 1000
            self.view.pivot = None
            self.view.dirty = True
            self.center.setText("工具长度已更新，请重新预演")
            self.error_label.setText("等待预演")

        def begin(self, mode):
            if mode == "stop":
                self.cancel.set()
                self.status.setText("正在停止…")
                return
            if self.worker is not None:
                return
            self.cancel.clear()
            self.busy(True)
            self.plot.points.clear()
            self.plot.update()
            self.progress.setValue(0)
            self.view.trail.clear()
            for trace in self.view.traces.values():
                trace.clear()
            self.linkage.setText("等待轨迹预演")
            self.status.setText("真机预演通过后将自动运动" if mode == "real" else "正在准备…")
            self.error_label.setText("检查起点与完整周期")
            if mode == "approach":
                self.status.setText("正在执行 S 曲线 MoveJ · 可随时停止 · 到位后不自动绕圈")
                self.center.setText("移至推荐起姿期间不固定工具尖端")
                self.error_label.setText("真机 MoveJ")
                self.linkage.setText("等待关节反馈")
            opts = {k: b.value() for k, b in self.boxes.items()}
            start = self.start.copy()
            if mode == "demo":
                # Demo never opens a serial port.
                mode = "sim"
                start = orbit_start(self.view.robot, opts["tip_mm"])
            self.view.tip = opts["tip_mm"] / 1000
            self.view.pivot = None
            if mode == "sim":
                self.view.pose(start)
            self.worker = Thread(target=self.work, args=(mode, start, opts))
            self.worker.start()

        def busy(self, running):
            for key, button in self.buttons.items():
                button.setEnabled(running if key == "stop" else not running)
            for box in self.boxes.values():
                box.setEnabled(not running)

        def work(self, mode, start, opts):
            def check():
                if self.cancel.is_set():
                    raise RuntimeError("已停止")
            def emit(kind, data):
                self.events.put((kind, data))
            try:
                robot = SO101PinocchioModel(CAMERA_URDF_PATH)
                cycles = opts.pop("cycles")
                if mode == "sim":
                    limits = ArmConfig.load(CONFIG).limits if CONFIG.exists() else DEMO_LIMITS
                    plan = plan_cycle(robot, start, robot.lower_limits, robot.upper_limits,
                                      limits, cancel=check, **opts)
                    emit("plan", (plan, plan.period, None))
                    start_time = time.monotonic()
                    for i in range(cycles * (len(plan.q)-1) + 1):
                        check()
                        q = plan.q[i % (len(plan.q)-1)]
                        drift = np.linalg.norm(tip_position(robot, q, plan.tip) - plan.center)
                        fraction = i / (cycles * (len(plan.q)-1))
                        self.cancel.wait(max(0., start_time + fraction * cycles * plan.period - time.monotonic()))
                        emit("sim", (q, fraction, drift))
                    message = "仿真完成 · 显示模型几何误差"
                elif mode == "approach":
                    config = ArmConfig.load(CONFIG)
                    check()
                    with open_bus(config.port, config.ids) as bus:
                        done = move_to_start(bus, config, robot, opts["tip_mm"], self.cancel, emit)
                    message = ("已到推荐起姿 · 请先进行真机只读预演" if done else "已停止移至起姿")
                else:
                    import serial
                    config = ArmConfig.load(CONFIG)
                    with serial.Serial(config.port, 1_000_000, timeout=.1, write_timeout=.1) as port:
                        port.reset_input_buffer()
                        describe_servos(port, config)
                        _, _, q, _, _ = prepare_position(port, config, robot)
                        emit("read", (q, tip_position(robot, q, opts["tip_mm"] / 1000)))
                        message = "实测 J1–J5 (°)    " + "   /   ".join(
                            f"{v:.2f}" for v in np.rad2deg(q)) + "    ·    已同步，未写入舵机"
                        if mode != "read":
                            message = execute(port, config, robot, opts, cycles, mode == "real", check, emit)
            except Exception as exc:
                message = f"{exc} · 真机可能保持最后目标" if mode in ("real", "approach") else str(exc)
            emit("done", message)

        def tick(self):
            while not self.events.empty():
                kind, data = self.events.get_nowait()
                if kind == "done":
                    self.worker.join()
                    self.worker = None
                    self.busy(False)
                    self.status.setText(data)
                    if self.closing:
                        self.close()
                        return
                elif kind == "approach":
                    self.start, fraction = data
                    self.synced = True
                    self.view.pose(self.start)
                    self.progress.setValue(round(fraction*100))
                    self.linkage.setText("实测 J1–J5 (°)    " + "   /   ".join(
                        f"{v:.2f}" for v in np.rad2deg(self.start)))
                elif kind in ("pose", "sim"):
                    q, fraction, drift = data
                    if kind == "pose":
                        self.start = q.copy()
                    self.view.pose(q)
                    self.view.track_links(q)
                    self.plot.append(self.view.robot.forward_kinematics(q)["rotation"][:, 2])
                    self.progress.setValue(round(fraction*100))
                    self.error_label.setText(f"固定点偏差   {drift*1000:.3f} mm")
                else:
                    if kind == "read":
                        self.synced = True
                        self.start, center = data
                        self.view.pose(self.start)
                        self.error_label.setText("已读取起点")
                    else:
                        plan, period, peak = data
                        elbow, wrist, spans = linkage_spans(self.view.robot, plan)
                        self.linkage.setText(f"预计肘部跨度 {elbow:.1f} mm   ·   腕部 {wrist:.1f} mm"
                                             f"   ·   J5 行程 {spans[4]:.2f}°"
                                             + ("   ·   腕转为主" if spans[4] > max(spans[:4]) else ""))
                        center = plan.center
                        self.plot.reset(plan.angles[0], np.deg2rad(plan.cone_deg))
                        self.status.setText(f"规划周期 {period:.2f} s · 运行时通信延迟可能延长周期")
                        if peak is not None:
                            self.error_label.setText(f"量化预估峰值 {peak*1000:.3f} mm")
                    self.view.pivot = center.copy()
                    self.view.dirty = True
                    base = self.view.robot.get_frame_pose(np.zeros(5), "shoulder_pan")["position"]
                    radius = np.linalg.norm((center - base)[:2]) * 1000
                    self.center.setText("固定点 XYZ (mm)    " + "    /    ".join(f"{v:.2f}" for v in center)
                                        + f"    ·    距 J1 轴 {radius:.1f} mm")
            self.view.draw()

        def closeEvent(self, event):
            if self.worker is not None:
                self.closing = True
                self.cancel.set()
                event.ignore()
                return
            self.timer.stop()
            self.view.renderer.close()
            event.accept()

    app = QApplication.instance() or QApplication(sys.argv)
    window = Workbench()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
