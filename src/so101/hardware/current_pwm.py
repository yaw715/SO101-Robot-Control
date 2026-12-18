"""Five-axis STS3215 synchronous feedback and volatile PWM mode transitions."""
from contextlib import contextmanager
from dataclasses import dataclass
import time

from .sts3215 import _sync_write


def signed(word, bit):
    if not 0 <= word < bit * 2:
        raise ValueError("反馈字越界")
    return -(word - bit) if word & bit else word


def pwm_word(value):
    if type(value) is not int or abs(value) > 1000:
        raise ValueError("PWM 必须为 -1000~1000 整数")
    return 1024 - value if value < 0 else value


@dataclass(frozen=True)
class Feedback:
    position: int
    load: int
    ma: float
    volts: float
    temperature: int
    status: int


class PwmBus:
    def __init__(self, port, ids):
        if len(ids) != 5 or len(set(ids)) != 5 or not all(1 <= i <= 253 for i in ids):
            raise ValueError("需要五个独立 ID")
        self.port, self.ids = port, ids

    def read(self, address, size):
        # FT-SCS Sync Read, collect one status packet per ID in one host read.
        body = bytes([254, len(self.ids) + 4, 0x82, address, size, *self.ids])
        request = b"\xff\xff" + body + bytes([~sum(body) & 255])
        if self.port.write(request) != len(request):
            raise OSError("Sync Read 请求不完整")
        stride = size + 6
        buf = self.port.read(stride * len(self.ids))
        if len(buf) != stride * len(self.ids):
            raise TimeoutError("Sync Read 反馈不完整")
        result = {}
        for i in range(0, len(buf), stride):
            frame = buf[i:i + stride]
            motor = frame[2]
            if (frame[:2] != b"\xff\xff" or frame[3] != size + 2 or motor in result
                    or motor not in self.ids or sum(frame[2:]) % 256 != 255 or frame[4]):
                raise OSError(f"Sync Read 应答异常 ID={motor} status={frame[4]}")
            result[motor] = frame[5:-1]
        return [result[i] for i in self.ids]

    def words(self, address, size=1):
        return [int.from_bytes(data, "little") for data in self.read(address, size)]

    def require(self, address, value, size=1):
        if self.words(address, size) != [value]*5:
            raise RuntimeError(f"寄存器 {address} 五轴回读不等于 {value}")

    def feedback(self, active=False):
        result = []
        for data in self.read(33 if active else 56, 38 if active else 15):
            if active and (data[0] != 2 or data[7] != 1 or data[22] != 1):
                raise RuntimeError("运行中 PWM 模式、使能或保存锁异常")
            b = data[-15:]
            result.append(Feedback(int.from_bytes(b[:2], "little"),
                                   signed(int.from_bytes(b[4:6], "little"), 1024),
                                   signed(int.from_bytes(b[13:15], "little"), 32768) * 6.5,
                                   b[6] / 10, b[7], b[9]))
        return result

    def pwm(self, values):
        _sync_write(self.port, 44, 2, self.ids, [pwm_word(v) for v in values])

    def set_all(self, address, value):
        _sync_write(self.port, address, 1, self.ids, [value]*5)
        self.require(address, value)

    def shutdown(self):
        # 即使清零写入失败也必须尝试断使能。未经确认禁止切模式。
        for attempt in range(3):
            try:
                try:
                    self.pwm([0]*5)
                finally:
                    _sync_write(self.port, 40, 1, self.ids, [0]*5)
                self.port.reset_input_buffer()
                self.require(40, 0)
                break
            except (OSError, RuntimeError):
                if attempt == 2:
                    raise
        self.require(44, 0, 2)
        self.require(55, 1)
        if any(m not in (0, 2) for m in self.words(33)):
            raise RuntimeError("未知运行模式")
        self.set_all(33, 0)
        self.require(40, 0)
        self.require(44, 0, 2)

    @contextmanager
    def session(self, verify_off):
        # 仅从外部支撑、五轴已断使能开始。始终保持 EEPROM 锁定。
        self.require(55, 1)
        self.require(40, 0)
        self.require(33, 0)
        self.require(44, 0, 2)
        try:
            self.set_all(33, 2)
            self.require(40, 0)
            self.require(44, 0, 2)
            self.require(55, 1)
            for _ in range(2):
                verify_off(self.feedback())
            self.set_all(40, 1)
            yield time.perf_counter()
        finally:
            try:
                self.shutdown()
            except (OSError, RuntimeError, ValueError, KeyboardInterrupt) as exc:
                raise RuntimeError("未确认清零、断使能或位置模式恢复，请托稳并独立断电") from exc
