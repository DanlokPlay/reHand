from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Iterable, Optional

from ..config import CURSOR_TUNING, CursorTuning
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
        left, right, top, bottom = zone_bounds(self.work_zone)
        normalized_x = clamp((x - left) / max(1e-6, right - left), 0.0, 1.0)
        normalized_y = clamp((y - top) / max(1e-6, bottom - top), 0.0, 1.0)
        if self.inverse_x:
            normalized_x = 1.0 - normalized_x
        return (
            self.screen.left + int(round(normalized_x * max(0, self.screen.width - 1))),
            self.screen.top + int(round(normalized_y * max(0, self.screen.height - 1))),
        )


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
