from __future__ import annotations

import math
from dataclasses import dataclass

from ..config import CURSOR_TUNING, CursorTuning


def _alpha(cutoff: float, dt: float) -> float:
    tau = 1.0 / (2.0 * math.pi * max(1e-6, cutoff))
    return 1.0 / (1.0 + tau / max(1e-6, dt))


@dataclass
class _LowPass:
    value: float | None = None

    def reset(self, value: float | None = None) -> None:
        self.value = value

    def update(self, value: float, alpha: float) -> float:
        if self.value is None:
            self.value = value
        else:
            self.value += (value - self.value) * alpha
        return self.value


class OneEuroFilter:
    """Adaptive low-pass filter with less lag during intentional movement."""

    def __init__(
        self,
        minimum_cutoff: float = CURSOR_TUNING.one_euro_min_cutoff,
        beta: float = CURSOR_TUNING.one_euro_beta,
        derivative_cutoff: float = CURSOR_TUNING.one_euro_derivative_cutoff,
    ) -> None:
        self.minimum_cutoff = float(minimum_cutoff)
        self.beta = float(beta)
        self.derivative_cutoff = float(derivative_cutoff)
        self._signal = _LowPass()
        self._derivative = _LowPass(0.0)
        self._last_raw: float | None = None
        self._last_at: float | None = None

    def reset(self, value: float | None = None, now: float | None = None) -> None:
        self._signal.reset(value)
        self._derivative.reset(0.0)
        self._last_raw = value
        self._last_at = now

    def update(self, value: float, now: float) -> float:
        value = float(value)
        now = float(now)
        if self._last_raw is None or self._last_at is None or now <= self._last_at:
            self.reset(value, now)
            return value
        dt = min(0.1, max(1e-4, now - self._last_at))
        derivative = (value - self._last_raw) / dt
        filtered_derivative = self._derivative.update(
            derivative,
            _alpha(self.derivative_cutoff, dt),
        )
        cutoff = self.minimum_cutoff + self.beta * abs(filtered_derivative)
        filtered = self._signal.update(value, _alpha(cutoff, dt))
        self._last_raw = value
        self._last_at = now
        return filtered


class OneEuroPointFilter:
    def __init__(self, tuning: CursorTuning = CURSOR_TUNING) -> None:
        self.x = OneEuroFilter(
            tuning.one_euro_min_cutoff,
            tuning.one_euro_beta,
            tuning.one_euro_derivative_cutoff,
        )
        self.y = OneEuroFilter(
            tuning.one_euro_min_cutoff,
            tuning.one_euro_beta,
            tuning.one_euro_derivative_cutoff,
        )

    def reset(self, x: float | None = None, y: float | None = None, now: float | None = None) -> None:
        self.x.reset(x, now)
        self.y.reset(y, now)

    def update(self, x: float, y: float, now: float) -> tuple[float, float]:
        return self.x.update(x, now), self.y.update(y, now)
