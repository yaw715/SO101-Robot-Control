"""SO-101 MoveJ / MoveL 工作台。滑块只改变预览，硬件通信在独立线程完成。"""

import json
from pathlib import Path
from queue import Queue
import sys
from threading import Event, Thread
import time

import mujoco
import numpy as np
from PySide6.QtCore import QIODevice, QSaveFile, Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QAbstractSpinBox, QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFrame, QGridLayout, QHBoxLayout,
    QLabel, QLineEdit, QProgressBar, QPushButton, QSlider,
    QSizePolicy, QVBoxLayout, QWidget,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from config import motion_limits as demo
from config.robot_config import ARM_JOINT_NAMES, MJCF_PATH, URDF_PATH
from so101.hardware.movej import (
    LINEAR_METHODS, MOVEL, MOVEL_POSE, ArmConfig, MotionLimits, execute_motion,
    open_bus, plan_motion, read_position, read_register,
)
from so101.model.pinocchio_model import SO101PinocchioModel
from so101.motion import SO101MotionPlanner


CONFIG_PATH = ROOT / "config/local/movej.json"
POINTS_PATH = ROOT / "config/local/movej_points.json"
POINT_COUNT = 5
METHODS = {
    "S 曲线": "s_curve",
    "梯形速度": "trapezoidal",
    "三次多项式": "cubic",
    "五次多项式": "quintic",
}
JOINT_LABELS = ["肩部旋转", "肩部俯仰", "肘部弯曲", "腕部俯仰", "腕部旋转"]
DEMO_LIMITS = MotionLimits(
    demo.DEMO_VELOCITY_LIMITS, demo.DEMO_ACCELERATION_LIMITS, demo.DEMO_JERK_LIMITS
)


class ArmView(QLabel):
    """在同一窗口内渲染 MuJoCo，用末端 site 的历史位置绘制轨迹。"""

    def __init__(self):
        super().__init__()
        self.setMinimumSize(480, 360)
        self.setAlignment(Qt.AlignCenter)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.model = mujoco.MjModel.from_xml_path(str(MJCF_PATH))
        self.data = mujoco.MjData(self.model)
        self.addresses = [self.model.joint(name).qposadr[0] for name in ARM_JOINT_NAMES]
        self.model.vis.global_.offwidth = 960
        self.model.vis.global_.offheight = 800
        self.renderer = mujoco.Renderer(self.model, height=800, width=960)
        self.camera = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(self.camera)
        self.camera.lookat[:] = [0.12, 0, 0.16]
        self.camera.distance = 0.91
        self.camera.azimuth = 238
        self.camera.elevation = -20
        self.trail = []
        self.dirty = True

    def pose(self, q, trace=False):
        self.data.qpos[self.addresses] = q
        mujoco.mj_forward(self.model, self.data)
        if not trace:
            self.trail.clear()
        else:
            point = self.data.site("gripperframe").xpos.copy()
            if not self.trail or np.linalg.norm(point - self.trail[-1]) > 0.001:
                self.trail.append(point)
        self.dirty = True

    def draw(self):
        if not self.dirty:
            return
        self.renderer.update_scene(self.data, camera=self.camera)
        scene = self.renderer.scene
        for a, b in zip(self.trail, self.trail[1:]):
            if scene.ngeom >= scene.maxgeom:
                break
            geom = scene.geoms[scene.ngeom]
            kind = mujoco.mjtGeom.mjGEOM_CAPSULE
            mujoco.mjv_initGeom(geom, kind, np.zeros(3), a, np.eye(3).ravel(),
                               np.array([0.1, 0.95, 0.85, 1], dtype=np.float32))
            mujoco.mjv_connector(geom, kind, 0.0016, a, b)
            scene.ngeom += 1
        frame = self.renderer.render()
        height, width = frame.shape[:2]
        image = QImage(frame.data, width, height, frame.strides[0], QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(image).scaled(
            self.size(), Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation
        )
        self.setPixmap(pixmap)
        self.dirty = False

    def resizeEvent(self, event):
        self.dirty = True
        super().resizeEvent(event)

    def mousePressEvent(self, event):
        self.previous = event.position()

    def mouseMoveEvent(self, event):
        delta = event.position() - self.previous
        self.previous = event.position()
        self.camera.azimuth -= delta.x() * 0.4
        self.camera.elevation = np.clip(self.camera.elevation - delta.y() * 0.4, -89, 0)
        self.dirty = True

    def wheelEvent(self, event):
        self.camera.distance = np.clip(self.camera.distance - event.angleDelta().y() / 1600, .35, 2.0)
        self.dirty = True


class MotionWorkbench(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SO-101   /   MoveJ + MoveL")
        self.resize(1160, 730)
        self.planner = SO101MotionPlanner(SO101PinocchioModel(URDF_PATH))
        self.start = demo.DEMO_Q_START.copy()
        self.trajectory = None
        self.worker = None
        self.events = Queue()
        self.cancel = Event()
        self.closing = False
        self.build_ui()
        self.load_points()
        self.view.pose(self.start)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(16)

    def build_ui(self):
        self.setStyleSheet("""
            QWidget { background: #0c1624; color: #e9f0fa; font: 10pt "Microsoft YaHei UI"; }
            QLabel#brand { font: bold 17pt "Segoe UI"; color: #ffcc46; }
            QLabel#mode { color: #58dfcc; font-weight: bold; }
            QLabel#hint { color: #9eb1ca; font-size: 9pt; }
            QFrame#panel { background: #132236; border-radius: 12px; }
            QFrame#panel QLabel, QSlider { background: transparent; }
            QComboBox, QDoubleSpinBox, QLineEdit, QPushButton {
                background: #21354c; border: 1px solid #354b64; border-radius: 6px; padding: 7px;
            }
            QPushButton { font-weight: bold; padding: 10px; }
            QPushButton:hover { border-color: #64d7d1; }
            QPushButton#sim { background: #52dbc8; color: #0b2633; }
            QPushButton#real { background: #ffcc46; color: #34240c; }
            QPushButton:disabled, QPushButton#real:disabled, QPushButton#sim:disabled {
                background: #243447; color: #8598af;
            }
            QSlider::groove:horizontal { height: 5px; background: #344c65; border-radius: 2px; }
            QSlider::sub-page:horizontal { background: #52dbc8; }
            QSlider::handle:horizontal { width: 14px; margin: -5px 0; background: #e9ffff; border-radius: 7px; }
            QProgressBar { border: none; background: #203048; max-height: 5px; }
            QProgressBar::chunk { background: #52dbc8; }
        """)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(18)
        left = QVBoxLayout()
        layout.addLayout(left, 1)
        header = QHBoxLayout()
        header.addWidget(QLabel("SO-101", objectName="brand"))
        self.command = QComboBox()
        self.command.addItems(["MoveJ · 关节运动", "MoveL · 末端直线"])
        header.addWidget(self.command)
        self.constrain_orientation = QCheckBox("约束末端姿态")
        self.constrain_orientation.setToolTip("从起始姿态插值到目标姿态。五轴机械臂可能无法满足整段位姿约束。")
        self.constrain_orientation.hide()
        self.constrain_orientation.toggled.connect(self.update_linear_target)
        header.addWidget(self.constrain_orientation)
        header.addStretch()
        self.mode = QLabel("仿真就绪", objectName="mode")
        header.addWidget(self.mode)
        left.addLayout(header)
        self.view = ArmView()
        left.addWidget(self.view, 1)
        self.xyz = QLabel(objectName="mode")
        self.xyz.setWordWrap(True)
        self.xyz.hide()
        left.addWidget(self.xyz)
        left.addWidget(QLabel("拖动旋转视角   ·   滚轮缩放   ·   青色曲线为末端轨迹", objectName="hint"))
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setValue(0)
        left.addWidget(self.progress)
        self.status = QLabel("拖动滑块预览目标，仿真将从零位开始。")
        self.status.setWordWrap(True)
        self.status.setMinimumHeight(48)
        left.addWidget(self.status)
        self.point_panel = QWidget()
        points = QGridLayout(self.point_panel)
        points.setContentsMargins(0, 0, 0, 0)
        self.point_buttons = []
        for i in range(POINT_COUNT):
            button = QPushButton()
            button.clicked.connect(lambda checked=False, index=i: self.select_point(index))
            points.addWidget(button, 0, i)
            self.point_buttons.append(button)
        self.slot = QComboBox()
        self.slot.addItems([f"点位 {i+1}" for i in range(POINT_COUNT)])
        self.save = QPushButton("保存目标")
        self.clear = QPushButton("清除点位")
        self.save.clicked.connect(lambda: self.update_point(self.goal()))
        self.clear.clicked.connect(lambda: self.update_point(None))
        self.slot.currentIndexChanged.connect(self.refresh_points)
        self.sequence = QCheckBox("按编号连续执行")
        self.sequence.toggled.connect(self.update_execution_labels)
        points.addWidget(self.slot, 1, 0)
        points.addWidget(self.save, 1, 1)
        points.addWidget(self.clear, 1, 2)
        points.addWidget(self.sequence, 1, 3, 1, 2, Qt.AlignRight)
        left.addWidget(self.point_panel)

        panel = QFrame(objectName="panel")
        panel.setFixedWidth(390)
        layout.addWidget(panel)
        controls = QVBoxLayout(panel)
        controls.setContentsMargins(20, 18, 20, 18)
        controls.setSpacing(10)
        controls.addWidget(QLabel("目标关节角度", objectName="mode"))
        grid = QGridLayout()
        controls.addLayout(grid)
        self.sliders = []
        self.spins = []
        for i, label in enumerate(JOINT_LABELS):
            slider = QSlider(Qt.Horizontal)
            low = int(np.ceil(np.rad2deg(self.planner.lower_limits[i]) * 10))
            high = int(np.floor(np.rad2deg(self.planner.upper_limits[i]) * 10))
            slider.setRange(low, high)
            spin = QDoubleSpinBox()
            spin.setButtonSymbols(QAbstractSpinBox.NoButtons)
            spin.setDecimals(1)
            spin.setRange(low / 10, high / 10)
            spin.setSuffix("°")
            spin.setSingleStep(.1)
            spin.setKeyboardTracking(False)
            spin.setMinimumWidth(105)
            slider.valueChanged.connect(lambda value, box=spin: box.setValue(value / 10))
            spin.valueChanged.connect(lambda value, bar=slider: bar.setValue(round(value * 10)))
            spin.valueChanged.connect(self.preview)
            self.sliders.append(slider)
            self.spins.append(spin)
            grid.addWidget(QLabel(f"J{i+1}   {label}"), 2*i, 0)
            grid.addWidget(spin, 2*i, 1)
            grid.addWidget(slider, 2*i+1, 0, 1, 2)
        controls.addStretch()
        controls.addWidget(QLabel("轨迹规划"))
        self.method = QComboBox()
        self.method.addItems(list(METHODS))
        self.command.currentIndexChanged.connect(self.change_command)
        controls.addWidget(self.method)
        connection = QHBoxLayout()
        self.port = QLineEdit("COM5")
        self.port.setPlaceholderText("串口")
        self.read = QPushButton("读取真机位置")
        self.read.clicked.connect(lambda: self.hardware(read_only=True))
        connection.addWidget(self.port)
        connection.addWidget(self.read)
        controls.addLayout(connection)
        self.sim = QPushButton("仅仿真执行", objectName="sim")
        self.real = QPushButton("真机执行", objectName="real")
        self.sim.clicked.connect(self.simulate)
        self.real.clicked.connect(self.hardware)
        self.hint = QLabel(objectName="hint")
        self.hint.setWordWrap(True)
        controls.addWidget(self.hint)
        controls.addWidget(self.sim)
        controls.addWidget(self.real)
        self.config = None
        try:
            self.config = ArmConfig.load(CONFIG_PATH)
            self.port.setText(self.config.port)
            tolerance = np.rad2deg(self.config.goal_tolerance)
            self.hint.setText(f"单击真机执行将直接使能并移动五轴，结束后保持扭矩。到位容差 {tolerance:g}°。")
        except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
            self.hint.setText("未标定 · 仅仿真和只读可用\n请配置 config/local/movej.json 并重启")
            self.hint.setToolTip(str(exc))
        self.real.setEnabled(self.config is not None)

    def goal(self):
        return np.deg2rad([box.value() for box in self.spins])

    def motion_method(self):
        if self.command.currentIndex() == 1:
            return MOVEL_POSE if self.constrain_orientation.isChecked() else MOVEL
        return METHODS[self.method.currentText()]

    def change_command(self, index):
        if index == 1:
            self.joint_method = self.method.currentIndex()
            self.method.setCurrentIndex(0)
        else:
            self.method.setCurrentIndex(self.joint_method)
        self.method.setEnabled(index == 0)
        self.constrain_orientation.setVisible(index == 1)
        self.xyz.setVisible(index == 1)
        self.preview()

    def load_points(self):
        self.points = [None] * POINT_COUNT
        self.point_error = False
        try:
            if POINTS_PATH.exists():
                rows = json.loads(POINTS_PATH.read_text(encoding="utf-8-sig"))
                if not isinstance(rows, list) or len(rows) != POINT_COUNT:
                    raise ValueError("应包含五个点位槽")
                for i, row in enumerate(rows):
                    if row is None:
                        continue
                    if (not isinstance(row, list) or len(row) != len(self.spins)
                            or any(type(x) not in (int, float) or not box.minimum() <= x <= box.maximum()
                                   for x, box in zip(row, self.spins))):
                        raise ValueError(f"点位 {i+1} 的角度无效")
                    self.points[i] = np.deg2rad(row)
        except (OSError, ValueError, OverflowError) as exc:
            self.point_error = True
            self.point_panel.setEnabled(False)
            self.status.setText(f"请检查 {POINTS_PATH.name}：{exc}")
        self.refresh_points()

    def refresh_points(self):
        for i, (button, point) in enumerate(zip(self.point_buttons, self.points)):
            button.setEnabled(point is not None)
            button.setText(f"点位 {i+1}" if point is not None else f"{i+1} · 空")
            button.setToolTip("" if point is None else "  ".join(
                f"J{j+1} {angle:.1f}°" for j, angle in enumerate(np.rad2deg(point))
            ))
        filled = self.points[self.slot.currentIndex()] is not None
        self.save.setText("覆盖目标" if filled else "保存目标")
        self.clear.setEnabled(filled)
        available = any(point is not None for point in self.points)
        if not available:
            self.sequence.setChecked(False)
        self.sequence.setEnabled(available)

    def update_point(self, point):
        index = self.slot.currentIndex()
        updated = self.points.copy()
        updated[index] = point
        rows = [None if p is None else np.rad2deg(p).round(1).tolist() for p in updated]
        payload = json.dumps(rows, indent=2).encode("utf-8")
        try:
            POINTS_PATH.parent.mkdir(parents=True, exist_ok=True)
            file = QSaveFile(str(POINTS_PATH))
            if not file.open(QIODevice.WriteOnly) or file.write(payload) != len(payload) or not file.commit():
                raise OSError(file.errorString())
        except OSError as exc:
            self.status.setText(f"无法保存点位：{exc}")
            return
        self.points = updated
        self.refresh_points()
        self.status.setText(f"点位 {index+1} 已清除" if point is None else f"目标已保存到点位 {index+1}")

    def select_point(self, index):
        self.slot.setCurrentIndex(index)
        for spin, angle in zip(self.spins, np.rad2deg(self.points[index])):
            spin.setValue(angle)
        self.preview()
        self.status.setText(f"已载入点位 {index+1} · {self.point_buttons[index].toolTip()}")

    def targets(self):
        if self.sequence.isChecked():
            return [(i+1, q.copy()) for i, q in enumerate(self.points) if q is not None]
        return [(None, self.goal())]

    def update_execution_labels(self):
        multiple = self.sequence.isChecked()
        self.sim.setText("连续仿真执行" if multiple else "仅仿真执行")
        self.real.setText("真机连续执行" if multiple else "真机执行")

    def update_linear_target(self):
        if self.motion_method() in LINEAR_METHODS:
            x, y, z = self.planner.robot.forward_kinematics(self.goal())["position"] * 1000
            hint = ("姿态从起点插值到目标姿态" if self.constrain_orientation.isChecked()
                    else "仅约束位置，姿态和关节角可能变化")
            self.xyz.setText(f"目标 XYZ (mm)   {x:.1f}  /  {y:.1f}  /  {z:.1f}   ·   {hint}")

    def preview(self):
        self.sequence.setChecked(False)
        self.view.pose(self.goal())
        self.update_linear_target()
        self.mode.setText("目标预览")
        self.progress.setValue(0)
        self.status.setText(f"仿真起点 (°)   {np.round(np.rad2deg(self.start), 1)}")

    def busy(self, action=None):
        for widget in [*self.spins, *self.sliders, self.command, self.port, self.read, self.point_panel]:
            widget.setEnabled(action is None)
        self.constrain_orientation.setEnabled(action is None)
        self.method.setEnabled(action is None and self.motion_method() not in LINEAR_METHODS)
        if self.point_error:
            self.point_panel.setEnabled(False)
        self.sim.setEnabled(action in (None, "sim"))
        self.real.setEnabled(self.config is not None and action in (None, "real"))
        self.update_execution_labels()
        if action == "sim":
            self.sim.setText("停止仿真")
        if action == "real":
            self.real.setText("停止真机运动")
        if action:
            self.progress.setValue(0)

    def simulate(self):
        if self.trajectory is not None:
            self.trajectory = None
            self.mode.setText("仿真已停止")
            self.status.setText("再次执行将从原起点开始。")
            self.busy()
            return
        try:
            limits = self.config.limits if self.config else DEMO_LIMITS
            self.segments = []
            start = self.start
            for number, goal in self.targets():
                if np.allclose(start, goal):
                    continue
                try:
                    traj = plan_motion(self.planner, start, goal, self.motion_method(), limits)
                except (ValueError, RuntimeError) as exc:
                    if number is None:
                        raise
                    raise ValueError(f"点位 {number} · {exc}") from exc
                if traj is None:
                    continue
                self.segments.append((number, traj))
                start = traj.q[-1]
            if not self.segments:
                if self.motion_method() == MOVEL_POSE:
                    raise ValueError("MoveL 目标位姿与起点相同")
                if self.motion_method() == MOVEL:
                    raise ValueError("MoveL 末端位移不足 0.1 mm，请调整目标位置")
                raise ValueError("所有目标均与起点相同")
        except (ValueError, RuntimeError) as exc:
            self.status.setText(str(exc))
            return
        self.busy("sim")
        self.view.pose(self.start)
        self.segment_index = 0
        self.start_segment()

    def start_segment(self):
        number, self.trajectory = self.segments[self.segment_index]
        self.mode.setText("仿真执行中" if number is None else f"仿真 → 点位 {number}")
        self.status.setText(f"{self.method.currentText()}   ·   本段时长 {self.trajectory.duration:.2f} s")
        self.started = time.monotonic()

    def hardware(self, read_only=False):
        if self.worker is not None:
            self.cancel.set()
            self.status.setText("正在停止发送并请求保持位置…")
            return
        port = self.port.text().strip()
        if not port:
            self.status.setText("请输入串口名称")
            return
        if not read_only and (self.config is None or port != self.config.port):
            self.status.setText("串口与本机标定不匹配，请检查 config/local/movej.json")
            return
        self.busy("read" if read_only else "real")
        self.mode.setText("正在读取真机")
        self.status.setText(f"{port}   ·   检查五轴反馈…")
        self.cancel.clear()
        self.worker = Thread(target=self.run_bus, args=(
            port, read_only, self.targets(), self.motion_method()
        ))
        self.worker.start()

    def check_sequence(self, bus, targets, method):
        """连续执行前检查所有点位，实际下发时仍从实测起点重新规划。"""
        lower = read_register(bus, "Min_Position_Limit")
        upper = read_register(bus, "Max_Position_Limit")
        if method in LINEAR_METHODS:
            start = read_position(bus, self.config, self.planner)
        for number, goal in targets:
            if self.cancel.is_set():
                return
            try:
                if method in LINEAR_METHODS:
                    segment = plan_motion(self.planner, start, goal, method, self.config.limits)
                    if segment is None:
                        continue
                    start = segment.q[-1]
                    raw = self.config.encode(segment.q)
                else:
                    raw = self.config.encode(goal)
                if np.any((raw < lower) | (raw > upper)):
                    raise ValueError("超出舵机寄存器限位")
            except (ValueError, RuntimeError) as exc:
                raise ValueError(f"点位 {number} · {exc}") from exc

    def run_bus(self, port, read_only, targets, method):
        active_point = None

        def feedback(q, fraction):
            self.events.put(("pose", (q, (index + fraction) / len(targets))))

        try:
            ids = self.config.ids if self.config else [1, 2, 3, 4, 5]
            with open_bus(port, ids) as bus:
                if read_only:
                    raw = read_register(bus, "Present_Position")
                    message = f"编码器计数  {raw.tolist()}"
                    if self.config and port == self.config.port:
                        q = self.config.decode(raw)
                        if np.any((q < self.planner.lower_limits) | (q > self.planner.upper_limits)):
                            raise ValueError("实测关节超出模型范围")
                        self.events.put(("read", q))
                        message += " · 已同步仿真起点和目标"
                else:
                    if len(targets) > 1:
                        self.check_sequence(bus, targets, method)
                    for index, (number, goal) in enumerate(targets):
                        if self.cancel.is_set():
                            break
                        active_point = number
                        self.events.put(("running", (index, number)))
                        done = execute_motion(bus, self.config, self.planner, goal, method,
                                             self.cancel, confirm=None, feedback=feedback,
                                             skip_reached=number is not None)
                        if not done:
                            break
                        active_point = None
                    message = "执行已停止。" if self.cancel.is_set() else "真机已到位，保持扭矩。"
        except Exception as exc:
            context = f"点位 {active_point}" if active_point is not None else "通信或执行失败"
            message = f"{context} · {exc}"
        self.events.put(("finish", message))

    def handle_event(self, kind, value):
        if kind == "running":
            if not self.cancel.is_set():
                index, number = value
                if index == 0:
                    self.view.trail.clear()
                self.mode.setText("真机执行中" if number is None else f"真机 → 点位 {number}")
                self.status.setText("显示实测反馈 · 按停止真机运动可中止发送")
        elif kind == "pose":
            q, fraction = value
            self.view.pose(q, trace=True)
            self.progress.setValue(round(fraction * 100))
            self.start = q.copy()
        elif kind == "read":
            self.sequence.setChecked(False)
            self.start = value
            for spin, angle in zip(self.spins, np.rad2deg(value)):
                spin.setValue(angle)
            self.view.pose(value)
        elif kind == "finish":
            self.worker.join()
            self.worker = None
            self.busy()
            self.mode.setText("串口已关闭")
            self.status.setText(value)
            if self.closing:
                self.close()

    def tick(self):
        while not self.events.empty():
            self.handle_event(*self.events.get_nowait())
        if self.closing:
            return
        if self.trajectory is not None:
            traj = self.trajectory
            t = min(time.monotonic() - self.started, traj.duration)
            self.view.pose(np.array([np.interp(t, traj.t, col) for col in traj.q.T]), trace=True)
            self.progress.setValue(round(100 * (self.segment_index + t / traj.duration) / len(self.segments)))
            if t >= traj.duration:
                self.segment_index += 1
                if self.segment_index < len(self.segments):
                    self.start_segment()
                else:
                    self.trajectory = None
                    self.mode.setText("仿真完成")
                    self.busy()
        self.view.draw()

    def closeEvent(self, event):
        self.closing = True
        if self.worker is not None:
            self.cancel.set()
            event.ignore()
            return
        self.timer.stop()
        self.view.renderer.close()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MotionWorkbench()
    window.show()
    sys.exit(app.exec())
