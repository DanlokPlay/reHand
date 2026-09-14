from __future__ import annotations

import math
import statistics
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


@dataclass(frozen=True)
class PalmPose:
    x: float
    y: float
    scale: float
    reanchor_required: bool = False
    half_width: float = 0.0
    half_height: float = 0.0


class PalmPoseEstimator:
    """Estimate a stable palm center and its apparent size in camera pixels."""

    SUPPORT_INDICES = (0, 5, 9, 13, 17)
    SCALE_PAIRS = (
        (0, 5),
        (0, 9),
        (0, 13),
        (0, 17),
        (5, 9),
        (9, 13),
        (13, 17),
    )

    def __init__(
        self,
        scale_smoothing_seconds: float = CURSOR_TUNING.palm_scale_smoothing_seconds,
        scale_reanchor_ratio: float = CURSOR_TUNING.palm_scale_reanchor_ratio,
    ) -> None:
        self.scale_smoothing_seconds = scale_smoothing_seconds
        self.scale_reanchor_ratio = scale_reanchor_ratio
        self.center_history = MotionHistory()
        self.smoothed_scale: Optional[float] = None
        self.last_at: Optional[float] = None

    def reset(self) -> None:
        self.center_history.reset()
        self.smoothed_scale = None
        self.last_at = None

    @staticmethod
    def _pixel_distance(point_a, point_b, width: int, height: int) -> float:
        return math.hypot(
            (point_a.x - point_b.x) * width,
            (point_a.y - point_b.y) * height,
        )

    def update(
        self,
        hand_landmarks,
        frame_width: int,
        frame_height: int,
        now: Optional[float] = None,
    ) -> PalmPose:
        now = time.monotonic() if now is None else now
        landmarks = hand_landmarks.landmark
        support = [landmarks[index] for index in self.SUPPORT_INDICES]
        # Wrist + middle-finger MCP was the most stable control point in the
        # earlier absolute implementation. Finger tips and pinch geometry do
        # not participate, so forming a gesture cannot move the pointer by
        # itself.
        center_x = (landmarks[0].x + landmarks[9].x) / 2.0
        center_y = (landmarks[0].y + landmarks[9].y) / 2.0
        candidates = [
            self._pixel_distance(landmarks[first], landmarks[second], frame_width, frame_height)
            for first, second in self.SCALE_PAIRS
        ]
        raw_scale = max(1.0, statistics.median(candidates))

        reanchor_required = False
        if self.smoothed_scale is None or self.last_at is None:
            self.smoothed_scale = raw_scale
        else:
            scale_change = abs(raw_scale - self.smoothed_scale) / max(1.0, self.smoothed_scale)
            if scale_change >= self.scale_reanchor_ratio:
                self.smoothed_scale = raw_scale
                reanchor_required = True
            else:
                dt = max(0.001, min(0.1, now - self.last_at))
                alpha = 1.0 - math.exp(-dt / max(0.001, self.scale_smoothing_seconds))
                self.smoothed_scale += (raw_scale - self.smoothed_scale) * alpha
        self.last_at = now
        # Do not median-filter the anchor here: that costs one or two complete
        # landmark results. The final cursor smoother handles visible jitter.
        stable_pixel_x = center_x * frame_width
        stable_pixel_y = center_y * frame_height
        raw_pixel_x = center_x * frame_width
        raw_pixel_y = center_y * frame_height
        half_width = max(
            abs(float(point.x) * frame_width - raw_pixel_x) for point in support
        )
        half_height = max(
            abs(float(point.y) * frame_height - raw_pixel_y) for point in support
        )
        return PalmPose(
            stable_pixel_x,
            stable_pixel_y,
            self.smoothed_scale,
            reanchor_required,
            half_width,
            half_height,
        )


class AbsolutePalmMapper:
    """Map a stable palm pose to one unambiguous point on the primary screen."""

    def __init__(
        self,
        screen: ScreenRect,
        inverse_x: bool = True,
        tuning: CursorTuning = CURSOR_TUNING,
    ) -> None:
        self.screen = screen
        self.inverse_x = inverse_x
        self.tuning = tuning
        self.margin_x: Optional[float] = None
        self.margin_y: Optional[float] = None
        self.last_at: Optional[float] = None

    def reset(self, _current_cursor: Optional[tuple[int, int]] = None) -> None:
        self.margin_x = None
        self.margin_y = None
        self.last_at = None

    @property
    def anchored(self) -> bool:
        return self.margin_x is not None and self.margin_y is not None

    def _smooth_margin(self, current: Optional[float], target: float, dt: float) -> float:
        if current is None:
            return target
        alpha = 1.0 - math.exp(
            -dt / max(0.001, self.tuning.absolute_margin_smoothing_seconds)
        )
        return current + (target - current) * alpha

    def map_pose(
        self,
        pose: PalmPose,
        frame_width: int,
        frame_height: int,
        now: Optional[float] = None,
        allow_margin_update: bool = True,
    ) -> tuple[int, int]:
        now = time.monotonic() if now is None else float(now)
        width = max(1.0, float(frame_width))
        height = max(1.0, float(frame_height))
        center_x = clamp(pose.x / width, 0.0, 1.0)
        center_y = clamp(pose.y / height, 0.0, 1.0)
        target_margin_x = clamp(
            pose.half_width / width + self.tuning.absolute_margin_safety,
            self.tuning.absolute_margin_minimum_x,
            self.tuning.absolute_margin_maximum,
        )
        target_margin_y = clamp(
            pose.half_height / height + self.tuning.absolute_margin_safety,
            self.tuning.absolute_margin_minimum_y,
            self.tuning.absolute_margin_maximum,
        )
        dt = (
            0.0
            if self.last_at is None
            else max(0.001, min(0.1, now - self.last_at))
        )
        if self.margin_x is None or allow_margin_update:
            self.margin_x = self._smooth_margin(self.margin_x, target_margin_x, dt)
        if self.margin_y is None or allow_margin_update:
            self.margin_y = self._smooth_margin(self.margin_y, target_margin_y, dt)
        self.last_at = now
        normalized_x = clamp(
            (center_x - self.margin_x) / max(1e-6, 1.0 - 2.0 * self.margin_x),
            0.0,
            1.0,
        )
        normalized_y = clamp(
            (center_y - self.margin_y) / max(1e-6, 1.0 - 2.0 * self.margin_y),
            0.0,
            1.0,
        )
        if self.inverse_x:
            normalized_x = 1.0 - normalized_x
        return (
            self.screen.left
            + int(round(normalized_x * max(0, self.screen.width - 1))),
            self.screen.top
            + int(round(normalized_y * max(0, self.screen.height - 1))),
        )


class RelativeCursorMapper:
    """Linear relative cursor mapping normalized by the visible palm size."""

    def __init__(
        self,
        screen: ScreenRect,
        inverse_x: bool = True,
        gain: float = CURSOR_TUNING.relative_gain,
        deadzone_pixels: float = CURSOR_TUNING.relative_deadzone_pixels,
        maximum_delta_palms: float = CURSOR_TUNING.relative_max_delta_palms,
    ) -> None:
        self.screen = screen
        self.inverse_x = inverse_x
        self.gain = gain
        self.deadzone_pixels = deadzone_pixels
        self.maximum_delta_palms = maximum_delta_palms
        self.previous_pose: Optional[PalmPose] = None
        self.cursor_x = screen.left + max(0, screen.width - 1) / 2.0
        self.cursor_y = screen.top + max(0, screen.height - 1) / 2.0
        self.pending_x = 0.0
        self.pending_y = 0.0
        self.output = (int(round(self.cursor_x)), int(round(self.cursor_y)))

    @property
    def anchored(self) -> bool:
        return self.previous_pose is not None

    def reset(self, current_cursor: Optional[tuple[int, int]] = None) -> None:
        self.previous_pose = None
        self.pending_x = 0.0
        self.pending_y = 0.0
        if current_cursor is not None:
            self.cursor_x = float(current_cursor[0])
            self.cursor_y = float(current_cursor[1])
            self._clamp_cursor()
            self.output = (int(round(self.cursor_x)), int(round(self.cursor_y)))

    def _clamp_cursor(self) -> None:
        self.cursor_x = clamp(
            self.cursor_x,
            float(self.screen.left),
            float(self.screen.left + max(0, self.screen.width - 1)),
        )

    def seed_absolute(
        self,
        pose: PalmPose,
        frame_width: int,
        frame_height: int,
    ) -> tuple[int, int]:
        normalized_x = clamp(pose.x / max(1.0, float(frame_width)), 0.0, 1.0)
        normalized_y = clamp(pose.y / max(1.0, float(frame_height)), 0.0, 1.0)
        if self.inverse_x:
            normalized_x = 1.0 - normalized_x
        self.cursor_x = self.screen.left + normalized_x * max(0, self.screen.width - 1)
        self.cursor_y = self.screen.top + normalized_y * max(0, self.screen.height - 1)
        self._clamp_cursor()
        self.previous_pose = pose
        self.pending_x = 0.0
        self.pending_y = 0.0
        self.output = (int(round(self.cursor_x)), int(round(self.cursor_y)))
        return self.output

    def reanchor(self, pose: PalmPose) -> None:
        """Keep the system cursor still while accepting a corrected hand pose."""
        self.previous_pose = pose
        self.pending_x = 0.0
        self.pending_y = 0.0
        self.cursor_y = clamp(
            self.cursor_y,
            float(self.screen.top),
            float(self.screen.top + max(0, self.screen.height - 1)),
        )

    def update(
        self,
        pose: PalmPose,
        current_cursor: Optional[tuple[int, int]] = None,
    ) -> Optional[tuple[int, int]]:
        if self.previous_pose is None:
            self.reset(current_cursor)
            self.previous_pose = pose
            return None

        previous = self.previous_pose
        self.previous_pose = pose
        if pose.reanchor_required:
            self.pending_x = 0.0
            self.pending_y = 0.0
            return None

        scale = max(1.0, (previous.scale + pose.scale) / 2.0)
        delta_x_palms = (pose.x - previous.x) / scale
        delta_y_palms = (pose.y - previous.y) / scale
        if math.hypot(delta_x_palms, delta_y_palms) > self.maximum_delta_palms:
            self.pending_x = 0.0
            self.pending_y = 0.0
            return None
        if self.inverse_x:
            delta_x_palms *= -1.0

        self.pending_x += delta_x_palms * max(0, self.screen.width - 1) * self.gain
        self.pending_y += delta_y_palms * max(0, self.screen.height - 1) * self.gain
        if math.hypot(self.pending_x, self.pending_y) < self.deadzone_pixels:
            return None

        self.cursor_x += self.pending_x
        self.cursor_y += self.pending_y
        self.pending_x = 0.0
        self.pending_y = 0.0
        self._clamp_cursor()
        output = (int(round(self.cursor_x)), int(round(self.cursor_y)))
        if output == self.output:
            return None
        self.output = output
        return output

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
