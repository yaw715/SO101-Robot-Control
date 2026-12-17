"""Stage 12 · 相机版 MuJoCo 模型、位置环和模拟串口。"""

from contextlib import nullcontext
import json
import sys
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from config.robot_config import ARM_JOINT_NAMES, SO101_MODEL_DIR
from scripts import stage12_gravity_comp as stage
from so101.hardware.sts3215 import read_counts, read_position_state


def test_camera_gravity_matches_scene():
    model = mujoco.MjModel.from_xml_path(str(SO101_MODEL_DIR / "scene_gravity_comp.xml"))
    data = mujoco.MjData(model)
    dynamics = stage.SO101Dynamics(stage.SO101PinocchioModel(stage.CAMERA_URDF_PATH))
    for angles in ([0] * 5, [0, -20, 40, -20, 0], [10, -30, 20, 15, 45]):
        q = np.deg2rad(angles)
        for name, value in zip(ARM_JOINT_NAMES, q):
            data.joint(name).qpos[0] = value
        mujoco.mj_forward(model, data)
        expected = [data.qfrc_bias[model.joint(name).dofadr[0]] for name in ARM_JOINT_NAMES]
        np.testing.assert_allclose(stage.calculate(dynamics, q), expected, atol=1e-5)


@pytest.fixture
def config(tmp_path, monkeypatch):
    folder = tmp_path / "config/local"
    folder.mkdir(parents=True)
    (folder / "movej.json").write_text(json.dumps({
        "port": "FAKE", "motor_ids": [1, 2, 3, 4, 5],
        "reference_counts": [2048] * 5, "reference_deg": [0] * 5,
        "signs": [1, -1, 1, 1, 1], "min_counts": [500] * 5, "max_counts": [3500] * 5,
        "velocity_deg_s": [20] * 5, "acceleration_deg_s2": [50] * 5, "jerk_deg_s3": [200] * 5,
    }))
    monkeypatch.setattr(stage, "ROOT", tmp_path)
    return stage.ArmConfig.load(folder / "movej.json")


def test_read_only_once(config, monkeypatch, capsys):

    class ReadOnly:
        def reset_input_buffer(self):
            pass

        def write(self, request):
            assert request[:2] == b"\xff\xff" and request[3:5] == bytes([4, 2])
            assert sum(request[2:]) % 256 == 255
            motor, address, count = request[2], request[5], request[6]
            data = {0: [3, 7, 0, 9, 3, motor], 33: [0], 40: [0],
                    56: [0, 9 if motor == 2 else 8]}[address]
            assert len(data) == count
            body = bytes([motor, count + 2, 0, *data])
            self.reply = b"\xff\xff" + body + bytes([255 - sum(body) % 256])
            return len(request)

        def read(self, n):
            assert n == len(self.reply)
            return self.reply

    serial = SimpleNamespace(Serial=lambda *a, **kw: nullcontext(ReadOnly()))
    monkeypatch.setitem(sys.modules, "serial", serial)
    stage.main(["--once"])
    output = capsys.readouterr().out
    assert output.count("firmware=3.7") == 5
    assert "-22.50" in output and "g(q)" in output


def test_offline_never_opens_serial(monkeypatch):
    monkeypatch.setitem(sys.modules, "serial", None)
    stage.main(["--offline-deg", "0", "-20", "40", "-20", "0"])
    with pytest.raises(ValueError):
        stage.main(["--offline-deg", "0", "200", "0", "0", "0"])


@pytest.mark.parametrize("reply", [b"", bytes.fromhex("FF FF 01 04 00 00 08 00"),
                                   bytes.fromhex("FF FF 02 04 00 00 08 F1")])
def test_reject_bad_response(reply):
    port = SimpleNamespace(write=len, read=lambda n: reply)
    with pytest.raises(OSError):
        read_counts(port, 1)


@pytest.mark.parametrize("actual_k", [10, 16, 30, 100])
def test_drag_release_without_creep(actual_k):
    # 模拟不同刚度和恒定重力下的位置环，只有 1 秒施加手动位移。
    q = np.zeros(5)
    gravity = np.array([0, 0, -0.5, 0, 0])
    goal = gravity / actual_k
    controller = stage.GravityAssist(q, goal, np.ones(5), [16]*5, 0.6,
                                     np.deg2rad(2), np.deg2rad(0.8))
    for i in range(275):
        if 80 <= i < 130:
            q[2] += np.deg2rad(0.15)
        else:
            q += 0.32 * (goal - gravity / actual_k - q)
        goal = controller.step(q, gravity, 0.02)
        if i == 129:
            release = q.copy()
        if i == 180:
            settled = q.copy()
    assert not controller.dragging.any()
    assert np.rad2deg(q[2]) > 4
    np.testing.assert_allclose(q, release, atol=np.deg2rad(1.5))
    np.testing.assert_allclose(q, settled, atol=1e-6)


class PositionPort:
    def __init__(self):
        self.enabled = 0
        self.goals = [2500]*5
        self.writes = []
        self.status = 0

    def write(self, packet):
        assert packet[:2] == b"\xff\xff"
        assert packet[3] == len(packet) - 4 and sum(packet[2:]) % 256 == 255
        motor = packet[2]
        op, address, size = packet[4:7]
        if op == 2:
            if address == 9:
                data = bytes([0, 4, 0, 12])
            else:
                assert (address, size) == (33, 34)
                data = bytearray(size)
                data[7] = self.enabled
                data[9:11] = self.goals[motor-1].to_bytes(2, "little")
                data[23:25] = (2048).to_bytes(2, "little")
                data[32] = self.status
            body = bytes([motor, size+2, 0]) + data
            self.reply = b"\xff\xff" + body + bytes([~sum(body) & 255])
        else:
            assert (motor, op) == (254, 131)
            assert list(packet[7:-1:size+1]) == [1, 2, 3, 4, 5]
            values = [int.from_bytes(packet[i:i+size], "little")
                      for i in range(8, len(packet)-1, size+1)]
            if address == 42:
                assert size == 2
                self.goals = values
            else:
                assert (address, size) == (40, 1) and values == [1]*5
                assert self.goals == [2048]*5
                self.enabled = 1
            self.writes.append((address, values))
        return len(packet)

    def read(self, n):
        assert len(self.reply) == n
        return self.reply


def test_run_with_mock_servos(config, monkeypatch):
    port = PositionPort()
    clock = SimpleNamespace(now=0.0)
    clock.perf_counter = lambda: clock.now
    clock.sleep = lambda dt: setattr(clock, "now", clock.now + dt)
    monkeypatch.setattr(stage, "time", clock)
    dynamics = stage.SO101Dynamics(stage.SO101PinocchioModel(stage.CAMERA_URDF_PATH))
    args = SimpleNamespace(seconds=1.6, gain=0.6, stiffness=[16]*5, max_offset=2, deadband=0.8)
    stage.run_assist(port, config, dynamics, args)
    assert [a for a, _ in port.writes[:2]] == [42, 40]
    assert port.goals[1] > 2048 and port.goals[2] < 2048  # J2 的编码器方向相反
    assert np.abs(config.decode(np.array(port.goals))).max() <= np.deg2rad(2.05)
    assert port.enabled == 1
    port.status = 1
    with pytest.raises(RuntimeError, match="报警"):
        read_position_state(port, 1)


def test_invalid_gain_and_watchdog():
    q = np.zeros(5)
    with pytest.raises(ValueError):
        stage.GravityAssist(q, q, np.ones(5), [0]*5, 0.6, 0.03, 0.01)
    control = stage.GravityAssist(q, q, np.ones(5), [16]*5, 0.6, 0.03, 0.01)
    with pytest.raises(RuntimeError, match="超时"):
        control.step(q, q, 0.11)


def test_compensation_changes_with_load_without_integrating():
    q = np.zeros(5)
    control = stage.GravityAssist(q, q, np.ones(5), [16]*5, 0.6, 0.03, 0.01)
    for _ in range(70):
        control.step(q, q, 0.02)
    gravity = np.array([0, -0.4, 1.2, 0, 0])
    for _ in range(120):
        goal = control.step(q, gravity, 0.02)
    np.testing.assert_allclose(goal, [0, -0.015, 0.03, 0, 0])


def test_interrupt_on_wrong_target_or_lost_enable(config):
    port = PositionPort()
    q = np.zeros(5)
    expected = np.full(5, 2048)
    with pytest.raises(RuntimeError, match="使能"):
        stage.snapshot(port, config, q - 1, q + 1, expected)
    port.enabled = 1
    with pytest.raises(RuntimeError, match="回读"):
        stage.snapshot(port, config, q - 1, q + 1, expected)
    assert not port.writes
