"""All I/O below is a byte-level in-memory STS bus."""
from types import SimpleNamespace
import json
import numpy as np
import pytest

from scripts import stage14_current_pwm as stage
from so101.control.current_loop import CurrentLoop
from so101.hardware.current_pwm import PwmBus, pwm_word, signed


class Port:
    def __init__(self):
        self.reg = {i: bytearray(71) for i in range(1, 6)}
        self.writes = []
        self.reply = b""
        self.drop = False
        for r in self.reg.values():
            r[55] = 1
            r[56:58] = (2048).to_bytes(2, "little")
            r[62:64] = bytes([121, 30])

    def write(self, packet):
        assert packet[:3] == b"\xff\xff\xfe" and sum(packet[2:]) % 256 == 255
        assert packet[3] == len(packet) - 4
        op, address, width = packet[4:7]
        if op == 130:
            for mid in reversed(packet[7:-1]):
                data = self.reg[mid][address:address+width]
                body = bytes([mid, width + 2, 0]) + data
                self.reply += b"\xff\xff" + body + bytes([~sum(body) & 255])
        else:
            assert op == 131 and address in (33, 40, 44)
            values = []
            for k in range(7, len(packet)-1, width + 1):
                mid = packet[k]
                r = self.reg[mid]
                data = packet[k+1:k+1+width]
                if address == 33:
                    assert not r[40] and r[55] and not any(r[44:46])
                r[address:address+width] = data
                if address == 44:
                    r[60:62] = data
                    r[69] = int(any(data))
                values.append(int.from_bytes(data, "little"))
            self.writes.append((address, values))
        return len(packet)

    def read(self, n):
        data, self.reply = self.reply[:n], self.reply[n:]
        return data[:-1] if self.drop else data

    def reset_input_buffer(self):
        self.reply = b""


def test_push_speed_guard():
    assert stage.speed_limit(False, 100) == stage.speed_limit(True, .999) == 26
    assert stage.speed_limit(True, 1) == 40
    rate = np.deg2rad([1, -35, 0, 0, 0])
    stage.check_speed(rate, 40, "九帧速度", 2)
    with pytest.raises(RuntimeError, match="J2 -35.00"):
        stage.check_speed(rate, 26, "九帧速度", .5)
    with pytest.raises(RuntimeError, match="J2 -42.00"):
        stage.check_speed(rate * 1.2, 40, "滤波速度", 2)


def test_current_direction_slew_and_trip():
    loop = CurrentLoop([3, 3], 40)
    assert [loop.step(4, u, 0, .004) for u in [0, 5, 10]] == [5, 10, 15]
    assert [loop.step(-4, u, 0, .004) for u in [15, 0, 0, 0]] == [0, 0, 0, -5]
    assert not loop.samples and not loop.integral
    loop.step(-4, -5, 0, .004)
    with pytest.raises(RuntimeError):
        loop.step(-4, 5, 0, .004)
    for current, dt in [(200, .004), (0, .009), (-6.5, .004)]:
        with pytest.raises(RuntimeError):
            loop.step(-4, -5, current, dt)
    assert signed(pwm_word(-37), 1024) == -37


@pytest.mark.parametrize("fault", ["disabled", "mode", "lock", "pwm"])
def test_preflight_rejects_without_writes(fault):
    port = Port()
    port.reg[2][dict(disabled=40, mode=33, lock=55, pwm=44)[fault]] ^= 1
    with pytest.raises(RuntimeError), PwmBus(port, list(port.reg)).session(lambda frames: None):
        pytest.fail("entered")
    assert not port.writes


@pytest.mark.parametrize("interrupt", [True, False])
def test_mode_restore(interrupt):
    port = Port()
    bus = PwmBus(port, list(port.reg))
    with pytest.raises(KeyboardInterrupt if interrupt else RuntimeError):
        with bus.session(lambda frames: None):
            bus.pwm([-12, 8, 5, 0, 0])
            frames = bus.feedback(active=True)
            assert frames[0].load == -12 and frames[1].ma == 6.5
            if interrupt:
                raise KeyboardInterrupt
            port.reg[3][40] = 0
            bus.feedback(active=True)
    assert port.writes[-3:] == [(44, [0]*5), (40, [0]*5), (33, [0]*5)]


def test_loss_attempts_disable_even_without_reply():
    port = Port()
    with pytest.raises(RuntimeError, match="未确认"):
        with PwmBus(port, list(port.reg)).session(lambda frames: None):
            port.drop = True
    assert port.writes[-2:] == [(44, [0]*5), (40, [0]*5)]


@pytest.mark.parametrize("profile", ["local", "run37"])
def test_end_to_end_pwm(monkeypatch, profile):
    from so101.hardware import current_pwm
    from itertools import count
    ticks = count()
    clock = SimpleNamespace(perf_counter=lambda: next(ticks) * .0001)
    monkeypatch.setattr(stage, "time", clock)
    monkeypatch.setattr(current_pwm, "time", clock)
    port = Port()
    bus = PwmBus(port, list(port.reg))
    dynamics = stage.SO101Dynamics(stage.SO101PinocchioModel(stage.CAMERA_URDF_PATH))
    q0 = np.deg2rad([0, -54, 25, 68, -90])
    config = SimpleNamespace(decode=lambda counts: q0 + (counts - 2048)*np.pi/2048)
    monkeypatch.setattr(stage, "bounds", lambda *a: (q0 - 1, q0 + 1))
    cal = dict(offsets=[0]*5, voltage_v=[10, 13], current_limit_ma=[150]*5,
               drive_sign=np.ones(5), pitch_nm_per_sqrt_ma=np.full(3, .09),
               rotation_ma_per_nm=np.ones(2), feed_ma=[[3, 3]]*5, pwm_limit=[80]*5)
    if profile == "run37":
        from so101.control.run37 import parameters
        cal.update(profile=profile, feed_ma=parameters("feed_ma.json"))
    stage.experiment(bus, config, dynamics, cal, .1)
    assert any(a == 44 and any(u) for a, u in port.writes)
    assert port.writes[-1] == (33, [0]*5)
    with pytest.raises(ValueError, match="标定"):
        stage.load_calibration(stage.ROOT / "tests/missing_pwm.json", None, [], [], [])


def test_run37_retains_local_offsets(tmp_path):
    cfg = tmp_path / "movej.json"
    cfg.write_text("{}")
    path = tmp_path / "pwm.json"
    args = (cfg, list(range(1, 6)), [12]*5, [1, -20, 3, -4, 55])
    stage.capture(path, stage.identity(*args))
    cal = stage.load_calibration(path, *args, profile="run37")
    assert cal["offsets"] == args[-1]
    with pytest.raises(ValueError):
        stage.load_calibration(path, *args[:-1], [0]*5, profile="run37")
    with pytest.raises(RuntimeError):
        stage.checked_current(np.array([0, 200, 0, 0, 0]), cal)


def test_capture_is_not_a_calibration(tmp_path):
    cfg = tmp_path / "movej.json"
    cfg.write_text("{}")
    path = tmp_path / "current_pwm.json"
    args = (cfg, list(range(1, 6)), [4]*5, [0]*5)
    stage.capture(path, stage.identity(*args))
    with pytest.raises(FileExistsError):
        stage.capture(path, stage.identity(*args))
    with pytest.raises(ValueError):
        stage.load_calibration(path, *args)
    sample = json.loads(path.read_text())
    sample.update(drive_sign=[-1]*5, pitch_nm_per_sqrt_ma=[.08]*3, rotation_ma_per_nm=[10]*2,
                  feed_ma=[[2, 3]]*5, pwm_limit=[60]*5, current_limit_ma=[120]*5, voltage_v=[10, 13])
    path.write_text(json.dumps(sample))
    c = stage.load_calibration(path, *args)
    np.testing.assert_allclose(stage.current_targets(np.array([.1, -.08, .16, 0, -.1]), c),
                               [-1, 1, -4, 0, 1])
    cfg.write_text("changed")
    with pytest.raises(ValueError):
        stage.load_calibration(path, *args)
