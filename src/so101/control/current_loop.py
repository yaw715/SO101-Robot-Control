"""Run37 current loop port for SO-101. Apache-2.0, see third_party/run37.
Adapted from controller/{upright_control,current_feedback,current_tracking,joint_control}.py.
Changes: standalone per-axis state, explicit units, validation and bounded outputs.
"""
from collections import deque
import math


class CurrentLoop:
    """Signed mA to signed PWM counts (1000 counts = full duty)."""

    def __init__(self, factors, ceiling):
        if len(factors) != 2 or not all(math.isfinite(x) and x > 0 for x in factors):
            raise ValueError("需要负、正方向各一个有效的 PWM 电流系数")
        if type(ceiling) is not int or not 1 <= ceiling <= 1000:
            raise ValueError("PWM 限值错误")
        self.factors = factors
        self.ceiling = ceiling
        self.samples = deque(maxlen=5)
        self.integral = 0.
        self.last = self.age = 0
        self.off = 3

    def step(self, target, load, current_ma, dt):
        if not (0 < dt <= 0.008 and math.isfinite(target) and 0 <= current_ma < 200
                and -1000 <= load <= 1000):
            raise RuntimeError("电流环时序、目标或反馈异常")
        direction = 0 if abs(target) < 0.015 else (1 if target > 0 else -1)
        if (not direction or direction * self.last < 0
                or (not self.last and (self.off < 3 or load))):
            self.samples.clear()
            self.integral = 0.
            self.last = self.age = 0
            self.off += 1
            return 0
        self.off = 0
        error = 0.
        if self.age >= 2:
            if load * direction <= 0:
                raise RuntimeError("电流反馈与 PWM 驱动方向不符")
            self.samples.append(current_ma)
            if self.age >= 3:
                error = (abs(target) - sum(self.samples) / len(self.samples)) * 0.001
        ff = min(self.ceiling, 30 * math.sqrt(abs(target) / self.factors[int(direction > 0)]))
        integral = self.integral + 100.0 * error * dt
        raw = 0.001 * ff + 2.0 * error + integral
        lower = max(1, abs(self.last) - 5) * 0.001
        upper = min(self.ceiling, abs(self.last) + 5) * 0.001
        duty = max(lower, min(raw, upper))
        if (raw - duty) * error <= 0:
            self.integral = max(-0.007, min(0.007, integral))
        self.age += 1
        self.last = direction * round(1000 * duty)
        return self.last
