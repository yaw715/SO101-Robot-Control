"""SO-101 MoveJ 工作台。滑块只改变预览，硬件通信在独立线程完成。"""

from pathlib import Path
from queue import Queue
import sys
from threading import Event, Thread
import time

import mujoco
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QAbstractSpinBox, QApplication, QComboBox, QDoubleSpinBox, QFrame, QGridLayout, QHBoxLayout,
    QLabel, QLineEdit, QProgressBar, QPushButton, QSlider,
    QSizePolicy, QVBoxLayout, QWidget,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from config import motion_limits as demo
from config.robot_config import ARM_JOINT_NAMES, MJCF_PATH, URDF_PATH
from so101.hardware.movej import (
    ArmConfig, MotionLimits, execute_movej, open_bus, plan_movej, read_register,
)
from so101.model.pinocchio_model import SO101PinocchioModel
from so101.motion import SO101MotionPlanner


CONFIG_PATH = ROOT / "config/local/movej.json"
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


class MoveJWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SO-101   /   MoveJ")
        self.resize(1160, 730)
        self.planner = SO101MotionPlanner(SO101PinocchioModel(URDF_PATH))
        self.start = demo.DEMO_Q_START.copy()
        self.trajectory = None
        self.worker = None
        self.events = Queue()
        self.cancel = Event()
        self.closing = False
        self.build_ui()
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
        header.addWidget(QLabel("SO-101   /   MoveJ", objectName="brand"))
        header.addStretch()
        self.mode = QLabel("仿真就绪", objectName="mode")
        header.addWidget(self.mode)
        left.addLayout(header)
        self.view = ArmView()
        left.addWidget(self.view, 1)
        left.addWidget(QLabel("拖动旋转视角   ·   滚轮缩放   ·   青色曲线为末端轨迹", objectName="hint"))
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setValue(0)
        left.addWidget(self.progress)
        self.status = QLabel("拖动滑块预览目标，仿真将从零位开始。")
        self.status.setWordWrap(True)
        self.status.setMinimumHeight(48)
        left.addWidget(self.status)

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
            self.hint.setText("单击真机执行将直接使能并移动五轴，结束后保持扭矩。")
        except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
            self.hint.setText("未标定 · 仅仿真和只读可用\n请配置 config/local/movej.json 并重启")
            self.hint.setToolTip(str(exc))
        self.real.setEnabled(self.config is not None)

    def goal(self):
        return np.deg2rad([box.value() for box in self.spins])

    def preview(self):
        self.view.pose(self.goal())
        self.mode.setText("目标预览")
        self.progress.setValue(0)
        self.status.setText(f"仿真起点 (°)   {np.round(np.rad2deg(self.start), 1)}")

    def busy(self, action=None):
        for widget in [*self.spins, *self.sliders, self.method, self.port, self.read]:
            widget.setEnabled(action is None)
        self.sim.setEnabled(action in (None, "sim"))
        self.real.setEnabled(self.config is not None and action in (None, "real"))
        self.sim.setText("停止仿真" if action == "sim" else "仅仿真执行")
        self.real.setText("停止真机运动" if action == "real" else "真机执行")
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
            self.trajectory = plan_movej(
                self.planner, self.start, self.goal(), METHODS[self.method.currentText()], limits
            )
        except (ValueError, RuntimeError) as exc:
            self.status.setText(str(exc))
            return
        self.busy("sim")
        self.mode.setText("仿真执行中")
        self.status.setText(f"{self.method.currentText()}   ·   规划时长 {self.trajectory.duration:.2f} s")
        self.view.pose(self.start)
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
            port, read_only, self.goal(), METHODS[self.method.currentText()]
        ))
        self.worker.start()

    def run_bus(self, port, read_only, goal, method):
        def feedback(q, fraction):
            self.events.put(("pose", (q, fraction)))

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
                    self.events.put(("running", None))
                    done = execute_movej(bus, self.config, self.planner, goal, method,
                                         self.cancel, confirm=None, feedback=feedback)
                    message = "真机已到位，保持扭矩。" if done else "执行已取消或停止。"
        except Exception as exc:
            message = f"通信或执行失败 · {exc}"
        self.events.put(("finish", message))

    def handle_event(self, kind, value):
        if kind == "running":
            if not self.cancel.is_set():
                self.view.trail.clear()
                self.mode.setText("真机执行中")
                self.status.setText("显示实测反馈 · 按停止真机运动可中止发送")
        elif kind == "pose":
            q, fraction = value
            self.view.pose(q, trace=True)
            self.progress.setValue(round(fraction * 100))
            self.start = q.copy()
        elif kind == "read":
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
            self.progress.setValue(round(100 * t / traj.duration))
            if t >= traj.duration:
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
    window = MoveJWindow()
    window.show()
    sys.exit(app.exec())
