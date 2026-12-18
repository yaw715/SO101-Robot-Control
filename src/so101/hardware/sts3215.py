"""飞特 FT-SCS 读取和位置控制。协议见 https://ftservo.github.io/ftservo-wiki/ 。"""

from contextlib import contextmanager
import time
from typing import NamedTuple


class PositionState(NamedTuple):
    enabled: int
    goal: int
    position: int
    moving: int
    speed_raw: int


def read_position_state(port, motor_id, *, damping=False):
    # 33..66 一次读回模式、使能、目标、位置及报警，避免跨帧混用。
    return _position_state(read_bytes(port, motor_id, 33, 34), motor_id, damping)


def read_position_telemetry(port, motor_id):
    """Read P/D/I, position state, voltage and temperature in one reply."""
    data = read_bytes(port, motor_id, 21, 46)
    return _position_state(data[12:], motor_id, False), list(data[:3]), data[41], data[42]


def _position_state(data, motor_id, damping):
    if data[0] != 0 or data[32]:
        raise RuntimeError(f"ID={motor_id} 非位置模式或报警，mode={data[0]} status={data[32]}")
    position = int.from_bytes(data[23:25], "little")
    goal = int.from_bytes(data[9:11], "little")
    if position > 4095 or data[7] not in ((2,) if damping else (0, 1)):
        raise RuntimeError(f"ID={motor_id} 位置或使能状态异常")
    speed = int.from_bytes(data[25:27], "little")
    signed = -(speed & 0x7fff) if speed & 0x8000 else speed
    return PositionState(data[7], goal, position, data[33], signed)


def speed_unit_deg_s(port, motor_id):
    # 相位 BIT2 选择速度单位。仅回读，不修改 EEPROM。
    phase = read_bytes(port, motor_id, 18, 1)[0]
    return 6 * (0.0146 if phase & 4 else 0.732)


def _sync_write(port, address, size, ids, values):
    if not 1 <= len(ids) <= 5 or len(set(ids)) != len(ids):
        raise ValueError("需要 1 至 5 个不重复的舵机 ID")
    data = bytearray([address, size])
    for motor_id, value in zip(ids, values, strict=True):
        if not 1 <= motor_id <= 253:
            raise ValueError("无效的舵机 ID")
        data.append(motor_id)
        if address == 21:
            if len(value) != 2 or size != 2:
                raise ValueError("需要每轴 P、D 两个字节")
            data.extend(value)
        else:
            if not 0 <= value <= 4095 or int(value) != value:
                raise ValueError("无效的单圈目标")
            data.extend(int(value).to_bytes(size, "little"))
    body = bytes([0xfe, len(data) + 2, 0x83]) + data
    packet = b"\xff\xff" + body + bytes([~sum(body) & 0xff])
    if port.write(packet) != len(packet):
        raise OSError("同步指令发送不完整")


def write_goals(port, ids, counts):
    _sync_write(port, 42, 2, ids, counts)


def write_motion_rates(port, motor_id, *, speed=None, acceleration=None):
    """Write only the volatile position-mode speed and acceleration registers."""
    if speed is not None and (type(speed) is not int or not 0 <= speed <= 4095):
        raise ValueError("invalid position-mode speed count")
    if acceleration is not None and (type(acceleration) is not int or not 0 <= acceleration <= 254):
        raise ValueError("invalid position-mode acceleration count")
    if speed is not None:
        _sync_write(port, 46, 2, [motor_id], [speed])
    if acceleration is not None:
        _sync_write(port, 41, 1, [motor_id], [acceleration])


def enable_position(port, ids):
    _sync_write(port, 40, 1, ids, [1] * len(ids))


def _restore_base(port, motor, low, high):
    # 阻尼期间目标可能已远离实测角。先检查停稳，再对齐目标，最后恢复位置环。
    port.reset_input_buffer()
    samples = []
    for _ in range(25):
        time.sleep(0.02)
        state = read_position_state(port, motor, damping=True)
        if not low <= state.position <= high:
            raise RuntimeError("底座位置越界")
        samples.append(state.position)
        samples = samples[-5:]
        if len(samples) == 5 and max(samples) - min(samples) <= 1 and not state.speed_raw and not state.moving:
            break
    else:
        raise RuntimeError("底座未停稳")
    target = state.position
    write_goals(port, [motor], [target])
    check = read_position_state(port, motor, damping=True)
    if (check.goal != target or abs(check.position - target) > 1 or check.moving
            or check.speed_raw or not low <= check.position <= high):
        raise RuntimeError("底座目标未对齐")
    enable_position(port, [motor])
    after = read_position_state(port, motor)
    if after.enabled != 1 or after.goal != target or abs(after.position - target) > 2:
        raise RuntimeError("底座位置环恢复回读异常")


@contextmanager
def temporary_base_damping(port, motor, low, high):
    """仅切换底座的 40 号寄存器，保留原有 48 号转矩限制。"""
    state = read_position_state(port, motor)
    limit = int.from_bytes(read_bytes(port, motor, 48, 2), "little")
    if (state.enabled != 1 or state.moving or state.speed_raw or not low <= state.position <= high
            or not 0 < limit <= 1000):
        raise RuntimeError("J1 需要在位置环使能、静止且转矩限制有效时切换")
    print(f"J1 阻尼实验 · 转矩限制寄存器 {limit} · 无主动位置保持，退出前请停稳底座")
    try:
        _sync_write(port, 40, 1, [motor], [2])
        read_position_state(port, motor, damping=True)
        yield
    finally:
        try:
            _restore_base(port, motor, low, high)
        except (OSError, RuntimeError, KeyboardInterrupt) as exc:
            raise RuntimeError(f"J1 未确认恢复位置保持，请托稳并核对模式和目标，勿直接使能：{exc}") from exc
        print("J1 已在当前角度恢复位置保持并回读确认。")


# 对应本机 P=16、D=32、I=0。肩肘保留较高的保持刚度。
SOFT_PD = ((8, 24), (10, 26), (10, 26), (8, 24), (8, 24))


def _locked_gains(port, ids):
    gains = []
    for motor in ids:
        if read_bytes(port, motor, 55, 1) != b"\x01":
            raise RuntimeError(f"ID={motor} EEPROM 未锁定，拒绝写入增益")
        gains.append(tuple(read_bytes(port, motor, 21, 3)))
    return gains


def _restore_pd(port, ids, original):
    # 中断可能落在半帧上。单轴失联时仍恢复其余可确认已锁定的轴。
    port.reset_input_buffer()
    failures = []
    for motor, gains in zip(ids, original, strict=True):
        try:
            if _locked_gains(port, [motor])[0] != gains:
                _sync_write(port, 21, 2, [motor], [gains[:2]])
                if _locked_gains(port, [motor])[0] != gains:
                    raise RuntimeError("增益回读不一致")
        except (OSError, RuntimeError) as exc:
            failures.append(f"ID={motor} {exc}")
    if failures:
        raise RuntimeError("；".join(failures))


@contextmanager
def temporary_soft_gains(port, ids, *, j1_only=False):
    """只写 21、22，从不解锁 EEPROM。即使部分轴写入失败也尝试恢复。"""
    if len(ids) != 5:
        raise ValueError("需要五轴舵机 ID")
    if j1_only:
        ids = ids[:1]
    gains = SOFT_PD[:len(ids)]
    original = _locked_gains(port, ids)
    if original != [(16, 32, 0)] * len(ids):
        raise RuntimeError(f"柔顺档仅针对 P/D/I=16/32/0，当前为 {original}，请检查原始增益")
    try:
        _sync_write(port, 21, 2, ids, gains)
        if _locked_gains(port, ids) != [(p, d, 0) for p, d in gains]:
            raise RuntimeError("临时 P/D 回读不一致，停止启动")
        yield
    finally:
        try:
            _restore_pd(port, ids, original)
        except (OSError, RuntimeError, KeyboardInterrupt) as exc:
            raise RuntimeError(f"未能确认 P/D 已恢复，请托稳机械臂，断电后检查增益：{exc}") from exc
        print("已回读确认所选舵机原始 P/D 已恢复。")


def read_bytes(port, motor_id, address, count):
    """单播 READ DATA (0x02)，校验帧头、应答 ID、长度、校验和及状态码。"""
    if not 1 <= motor_id <= 253 or not 0 <= address <= 255 or not 1 <= count <= 253:
        raise ValueError("无效的舵机 ID、寄存器地址或读取长度")
    body = bytes([motor_id, 4, 0x02, address, count])
    request = b"\xff\xff" + body + bytes([~sum(body) & 0xff])
    if port.write(request) != len(request):
        raise OSError("未能完整发送读请求")
    frame = port.read(count + 6)
    label = f"ID={motor_id} addr={address}"
    if len(frame) != count + 6:
        raise TimeoutError(f"{label} 读取超时，收到 {len(frame)}/{count + 6} 字节")
    if frame[:4] != bytes([255, 255, motor_id, count + 2]) or sum(frame[2:]) % 256 != 255:
        raise OSError(f"{label} 应答帧或校验和错误")
    if frame[4]:
        raise RuntimeError(f"{label} 舵机状态异常 0x{frame[4]:02x}")
    return frame[5:-1]


def read_identity(port, motor_id):
    major, minor, endian, low, high, reported_id = read_bytes(port, motor_id, 0, 6)
    model = low | high << 8
    if reported_id != motor_id or endian != 0 or model != 777:
        raise RuntimeError(f"ID={motor_id} 型号或字节序不匹配，model={model}, endian={endian}")
    mode = read_bytes(port, motor_id, 33, 1)[0]
    enabled = read_bytes(port, motor_id, 40, 1)[0]
    return model, major, minor, mode, enabled


def read_counts(port, motor_id):
    raw = int.from_bytes(read_bytes(port, motor_id, 56, 2), "little")
    if raw > 4095:
        raise ValueError(f"ID={motor_id} 位置超出单圈标定范围，raw={raw}")
    return raw
