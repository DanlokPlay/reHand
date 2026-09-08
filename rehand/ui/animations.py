from __future__ import annotations

import math
import time
from dataclasses import dataclass, field


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def ease_out_cubic(value: float) -> float:
    value = clamp01(value)
    return 1.0 - (1.0 - value) ** 3


def ease_in_out(value: float) -> float:
    value = clamp01(value)
    return value * value * (3.0 - 2.0 * value)


@dataclass
class AnimatedValue:
    value: float = 0.0
    target: float = 0.0
    speed: float = 8.0
    updated_at: float = field(default_factory=time.monotonic)

    def set_target(self, target: float) -> None:
        self.target = clamp01(target)

    def update(self, now: float | None = None) -> float:
        now = time.monotonic() if now is None else now
        dt = max(0.0, min(0.1, now - self.updated_at))
        self.updated_at = now
        blend = 1.0 - math.exp(-self.speed * dt)
        self.value += (self.target - self.value) * blend
        if abs(self.target - self.value) < 0.001:
            self.value = self.target
        return self.value
