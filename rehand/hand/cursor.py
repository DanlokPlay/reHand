from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Iterable, Optional

from ..config import CURSOR_TUNING, HAND_TUNING, CursorTuning
from .gestures import clamp, tracking_point
from .tracker import zone_bounds


@dataclass(frozen=True)
class ScreenRect:
    left: int
    top: int
    width: int
    height: int


class CursorMapper:
    def __init__(
        self,
        screen: ScreenRect,
        work_zone: Iterable[tuple[float, float]],
        inverse_x: bool = True,
    ) -> None:
        self.screen = screen
        self.work_zone = tuple(work_zone)
        self.inverse_x = inverse_x

    def map(self, hand_landmarks) -> tuple[int, int]:
        x, y = tracking_point(hand_landmarks)
        return self.map_point(x, y)

    def map_point(self, x: float, y: float) -> tuple[int, int]:
        left, right, top, bottom = zone_bounds(self.work_zone)
        normalized_x = clamp((x - left) / max(1e-6, right - left), 0.0, 1.0)
        normalized_y = clamp((y - top) / max(1e-6, bottom - top), 0.0, 1.0)
        if self.inverse_x:
            normalized_x = 1.0 - normalized_x
        return (
            self.screen.left + int(round(normalized_x * max(0, self.screen.width - 1))),
            self.screen.top + int(round(normalized_y * max(0, self.screen.height - 1))),
        )


@dataclass(frozen=True)
class MotionSample:
    timestamp: float
    x: float
    y: float


class MotionHistory:
    """Short, time-bounded coordinate memory with spike rejection."""

    def __init__(
        self,
        window_seconds: float = HAND_TUNING.motion_history_seconds,
        maximum_samples: int = HAND_TUNING.motion_history_size,
        minimum_cutoff: float = 3.0,
        velocity_gain: float = 0.8,
    ) -> None:
        self.window_seconds = window_seconds
        self.samples: deque[MotionSample] = deque(maxlen=maximum_samples)
        self.minimum_cutoff = minimum_cutoff
        self.velocity_gain = velocity_gain
        self.filtered_x: Optional[float] = None
        self.filtered_y: Optional[float] = None
        self.filtered_speed = 0.0
        self.last_at: Optional[float] = None
        self.last_median: Optional[tuple[float, float]] = None

    @property
    def current(self) -> Optional[tuple[float, float]]:
        if self.filtered_x is None or self.filtered_y is None:
            return None
        return self.filtered_x, self.filtered_y

    def reset(self) -> None:
        self.samples.clear()
        self.filtered_x = None
        self.filtered_y = None
        self.filtered_speed = 0.0
        self.last_at = None
        self.last_median = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / max(1e-6, 2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / max(1e-4, dt))

    def update(self, x: float, y: float, now: Optional[float] = None) -> tuple[float, float]:
        now = time.monotonic() if now is None else now
        if self.last_at is not None and now - self.last_at > self.window_seconds:
            self.reset()
        self.samples.append(MotionSample(now, clamp(x, 0.0, 1.0), clamp(y, 0.0, 1.0)))
        cutoff_time = now - self.window_seconds
        while self.samples and self.samples[0].timestamp < cutoff_time:
            self.samples.popleft()

        recent = tuple(self.samples)[-3:]
        median_x = sorted(sample.x for sample in recent)[len(recent) // 2]
        median_y = sorted(sample.y for sample in recent)[len(recent) // 2]
        if self.filtered_x is None or self.filtered_y is None or self.last_at is None:
            self.filtered_x, self.filtered_y = median_x, median_y
            self.last_median = (median_x, median_y)
            self.last_at = now
            return median_x, median_y

        dt = max(1e-4, min(0.1, now - self.last_at))
        previous_median = self.last_median or (median_x, median_y)
        raw_speed = math.hypot(
            median_x - previous_median[0], median_y - previous_median[1]
        ) / dt
        speed_alpha = self._alpha(1.0, dt)
        self.filtered_speed += (raw_speed - self.filtered_speed) * speed_alpha
        cutoff = self.minimum_cutoff + self.velocity_gain * self.filtered_speed
        alpha = self._alpha(cutoff, dt)
        self.filtered_x += (median_x - self.filtered_x) * alpha
        self.filtered_y += (median_y - self.filtered_y) * alpha
        self.last_median = (median_x, median_y)
        self.last_at = now
        return self.filtered_x, self.filtered_y


class AdaptiveCursorSmoother:
    def __init__(self, tuning: CursorTuning = CURSOR_TUNING) -> None:
        self.tuning = tuning
        self.smooth_x: Optional[float] = None
        self.smooth_y: Optional[float] = None
        self.last_move_at = 0.0
        self.output_x = 0
        self.output_y = 0

    def reset(self, x: int, y: int, now: Optional[float] = None) -> None:
        self.smooth_x = float(x)
        self.smooth_y = float(y)
        self.output_x = int(x)
        self.output_y = int(y)
        self.last_move_at = time.monotonic() if now is None else now

    def update(
        self,
        target_x: int,
        target_y: int,
        now: Optional[float] = None,
        movement_scale: float = 1.0,
    ) -> Optional[tuple[int, int]]:
        now = time.monotonic() if now is None else now
        if self.smooth_x is None or self.smooth_y is None:
            self.reset(target_x, target_y, now)
            return target_x, target_y
        if now - self.last_move_at < self.tuning.move_interval:
            return None

        scaled_target_x = self.smooth_x + (target_x - self.smooth_x) * clamp(
            movement_scale, 0.05, 1.0
        )
        scaled_target_y = self.smooth_y + (target_y - self.smooth_y) * clamp(
            movement_scale, 0.05, 1.0
        )
        dx = scaled_target_x - self.smooth_x
        dy = scaled_target_y - self.smooth_y
        distance = math.hypot(dx, dy)
        deadzone = self.tuning.deadzone_pixels + min(
            self.tuning.deadzone_max_pixels - self.tuning.deadzone_pixels,
            distance * 0.02,
        )
        if distance <= deadzone:
            self.last_move_at = now
            return None
        response = clamp(distance / self.tuning.fast_distance_pixels, 0.0, 1.0)
        alpha = self.tuning.smoothing_min_alpha + response * (
            self.tuning.smoothing_max_alpha - self.tuning.smoothing_min_alpha
        )
        self.smooth_x += dx * alpha
        self.smooth_y += dy * alpha
        output = (int(round(self.smooth_x)), int(round(self.smooth_y)))
        self.last_move_at = now
        if output == (self.output_x, self.output_y):
            return None
        self.output_x, self.output_y = output
        return output
