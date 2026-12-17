"""飞特 FT-SCS 读取和位置控制。协议见 https://ftservo.github.io/ftservo-wiki/ 。"""

from typing import NamedTuple


class PositionState(NamedTuple):
    enabled: int
    goal: int
    position: int
    moving: int


def read_position_state(port, motor_id):
    # 33..66 一次读回模式、使能、目标、位置及报警，避免跨帧混用。
    data = read_bytes(port, motor_id, 33, 34)
    if data[0] != 0 or data[32]:
        raise RuntimeError(f"ID={motor_id} 非位置模式或报警，mode={data[0]} status={data[32]}")
    position = int.from_bytes(data[23:25], "little")
    goal = int.from_bytes(data[9:11], "little")
    if position > 4095 or data[7] not in (0, 1):
        raise RuntimeError(f"ID={motor_id} 位置或使能状态异常")
    return PositionState(data[7], goal, position, data[33])


def _sync_write(port, address, size, ids, values):
    if not 1 <= len(ids) <= 5 or len(set(ids)) != len(ids):
        raise ValueError("需要 1 至 5 个不重复的舵机 ID")
    data = bytearray([address, size])
    for motor_id, value in zip(ids, values, strict=True):
        if not 1 <= motor_id <= 253 or not 0 <= value <= 4095 or int(value) != value:
            raise ValueError("无效的舵机 ID 或单圈目标")
        data.append(motor_id)
        data.extend(int(value).to_bytes(size, "little"))
    body = bytes([0xfe, len(data) + 2, 0x83]) + data
    packet = b"\xff\xff" + body + bytes([~sum(body) & 0xff])
    if port.write(packet) != len(packet):
        raise OSError("同步指令发送不完整")


def write_goals(port, ids, counts):
    _sync_write(port, 42, 2, ids, counts)


def enable_position(port, ids):
    _sync_write(port, 40, 1, ids, [1] * len(ids))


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
