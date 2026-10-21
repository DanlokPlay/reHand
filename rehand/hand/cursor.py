from __future__ import annotations
import math
import statistics
from ..clock import monotonic
from dataclasses import dataclass
from typing import Optional
from ..config import CURSOR_TUNING, ControlArea, CursorTuning
from .gestures import PALM_ANCHOR_WEIGHTS, clamp, tracking_point

@dataclass(frozen=True)
class ScreenRect:
    left: int
    top: int
    width: int
    height: int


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
        self.smoothed_scale: Optional[float] = None
        self.smoothed_radius: Optional[float] = None
        self.last_at: Optional[float] = None
        self._anchor_reference = None

    def reset(self) -> None:
        self.smoothed_scale = None
        self.smoothed_radius = None
        self.last_at = None
        self._anchor_reference = None

    def _supported_anchor(self, hand, width, height, now):
        landmarks = hand.landmark
        raw = tracking_point(hand)
        visible = [i for i in self.SUPPORT_INDICES
                   if .005 <= landmarks[i].x <= .995 and .005 <= landmarks[i].y <= .995]
        if self.last_at is not None and not 0 < now-self.last_at <= .18:
            self._anchor_reference = None
        if len(visible) == len(self.SUPPORT_INDICES):
            self._anchor_reference = ([(landmarks[i].x*width, landmarks[i].y*height)
                                      for i in self.SUPPORT_INDICES],
                                      (raw[0]*width, raw[1]*height))
        elif 0 not in visible and len(visible) >= 3 and self._anchor_reference is not None:
            old, anchor = self._anchor_reference
            pairs = [(old[self.SUPPORT_INDICES.index(i)],
                      (landmarks[i].x*width, landmarks[i].y*height)) for i in visible]
            first = tuple(sum(a[j] for a, _ in pairs)/len(pairs) for j in (0, 1))
            second = tuple(sum(b[j] for _, b in pairs)/len(pairs) for j in (0, 1))
            denom = sum((a[0]-first[0])**2+(a[1]-first[1])**2 for a, _ in pairs)
            if denom > 1:
                a = sum((p[0]-first[0])*(q[0]-second[0])
                        +(p[1]-first[1])*(q[1]-second[1]) for p, q in pairs)/denom
                b = sum((p[0]-first[0])*(q[1]-second[1])
                        -(p[1]-first[1])*(q[0]-second[0]) for p, q in pairs)/denom
                if .25 <= a*a+b*b <= 4:
                    dx, dy = anchor[0]-first[0], anchor[1]-first[1]
                    return ((second[0]+a*dx-b*dy)/width,
                            (second[1]+b*dx+a*dy)/height)
        return raw

    @staticmethod
    def _pixel_distance(point_a, point_b, width: int, height: int) -> float:
        return math.sqrt(
            ((point_a.x - point_b.x) * width) ** 2
            + ((point_a.y - point_b.y) * height) ** 2
            + ((getattr(point_a, "z", 0.0) - getattr(point_b, "z", 0.0)) * width) ** 2
        )

    def update(
        self,
        hand_landmarks,
        frame_width: int,
        frame_height: int,
        now: Optional[float] = None,
    ) -> PalmPose:
        now = monotonic() if now is None else now
        landmarks = hand_landmarks.landmark
        support = [landmarks[index] for index in self.SUPPORT_INDICES]
        center_x, center_y = self._supported_anchor(hand_landmarks, frame_width, frame_height, now)
        candidates = [
            self._pixel_distance(landmarks[first], landmarks[second], frame_width, frame_height)
            for first, second in self.SCALE_PAIRS
        ]
        raw_scale = max(1.0, statistics.median(candidates))
        center_z = sum(
            float(getattr(landmarks[index], "z", 0.0)) * weight
            for index, weight in PALM_ANCHOR_WEIGHTS
        )
        raw_radius = 0.85 * math.sqrt(sum(
                ((float(point.x) - center_x) * frame_width) ** 2
                + ((float(point.y) - center_y) * frame_height) ** 2
                + ((float(getattr(point, "z", 0.0)) - center_z) * frame_width) ** 2
            for point in support
        ) / len(support))

        reanchor_required = False
        if self.smoothed_scale is None or self.last_at is None:
            self.smoothed_scale = raw_scale
            self.smoothed_radius = raw_radius
        else:
            dt = max(0.001, min(0.1, now - self.last_at))
            alpha = 1.0 - math.exp(-dt / max(0.001, self.scale_smoothing_seconds))
            scale_change = abs(raw_scale - self.smoothed_scale) / max(1.0, self.smoothed_scale)
            if scale_change >= self.scale_reanchor_ratio:
                self.smoothed_scale += (raw_scale - self.smoothed_scale) * alpha
                reanchor_required = True
            else:
                self.smoothed_scale += (raw_scale - self.smoothed_scale) * alpha
            self.smoothed_radius += (raw_radius - self.smoothed_radius) * alpha
        self.last_at = now
        # Do not median-filter the anchor here: that costs one or two complete
        # landmark results. The final cursor smoother handles visible jitter.
        stable_pixel_x = center_x * frame_width
        stable_pixel_y = center_y * frame_height
        # A circular 3D palm radius does not expand or shrink when the hand
        # rolls in the image. Fusion uses it as a stable size estimate.
        half_width = self.smoothed_radius
        half_height = self.smoothed_radius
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
        *,
        control_area: ControlArea | None = None,
    ) -> None:
        self.screen = screen
        self.inverse_x = inverse_x
        self.tuning = tuning
        self.control_area = control_area or ControlArea(
            tuning.absolute_control_left, tuning.absolute_control_right,
            tuning.absolute_control_top, tuning.absolute_control_bottom,
        )
        self._mapped = False

    def reset(self, _current_cursor: Optional[tuple[int, int]] = None) -> None:
        self._mapped = False

    @property
    def anchored(self) -> bool:
        return self._mapped

    def map_pose(
        self,
        pose: PalmPose,
        frame_width: int,
        frame_height: int,
        now: Optional[float] = None,
    ) -> tuple[int, int]:
        width = max(1.0, float(frame_width))
        height = max(1.0, float(frame_height))
        center_x = clamp(pose.x / width, 0.0, 1.0)
        center_y = clamp(pose.y / height, 0.0, 1.0)
        # The asymmetric control rectangle leaves space for extended fingers
        # above the palm anchor and for the wrist below it. Its coordinates
        # stay fixed across gestures, depth changes and tracking restarts.
        self._mapped = True
        area = self.control_area
        normalized_x = clamp(
            (center_x - area.left)
            / max(1e-6, area.right - area.left),
            0.0,
            1.0,
        )
        normalized_y = clamp(
            (center_y - area.top)
            / max(1e-6, area.bottom - area.top),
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


class AdaptiveCursorSmoother:
    def __init__(self, tuning: CursorTuning = CURSOR_TUNING) -> None:
        self.tuning = tuning
        self.smooth_x: Optional[float] = None
        self.smooth_y: Optional[float] = None
        self.last_move_at = 0.0
        self.output_x = 0
        self.output_y = 0
        self.last_target: Optional[tuple[int, int]] = None
        self.target_changed_at = 0.0

    def reset(self, x: int, y: int, now: Optional[float] = None) -> None:
        self.smooth_x = float(x)
        self.smooth_y = float(y)
        self.output_x = int(x)
        self.output_y = int(y)
        self.last_move_at = monotonic() if now is None else now
        self.last_target = (int(x), int(y))
        self.target_changed_at = self.last_move_at

    def update(
        self,
        target_x: int,
        target_y: int,
        now: Optional[float] = None,
        movement_scale: float = 1.0,
        *,
        precise: bool = False,
    ) -> Optional[tuple[int, int]]:
        now = monotonic() if now is None else float(now)
        if self.smooth_x is None or self.smooth_y is None:
            self.reset(target_x, target_y, now)
            return target_x, target_y

        target = (int(target_x), int(target_y))
        if target != self.last_target:
            self.last_target = target
            self.target_changed_at = now

        dt = now - self.last_move_at if self.last_move_at else 0.016
        if dt < 0.003:
            return None

        scaled_target_x = self.smooth_x + (target_x - self.smooth_x) * clamp(
            movement_scale, 0.0, 1.0
        )
        scaled_target_y = self.smooth_y + (target_y - self.smooth_y) * clamp(
            movement_scale, 0.0, 1.0
        )
        dx = scaled_target_x - self.smooth_x
        dy = scaled_target_y - self.smooth_y
        distance = math.hypot(dx, dy)
        deadzone = self.tuning.deadzone_pixels + min(
            self.tuning.deadzone_max_pixels - self.tuning.deadzone_pixels,
            distance * 0.02,
        )
        # A small moving target is usually landmark noise. If it stops at a
        # precise position, gradually remove the noise gate so the cursor can
        # finish a deliberate small adjustment without a permanent offset.
        settled = clamp(
            (now - self.target_changed_at - self.tuning.cursor_settle_delay_seconds)
            / max(0.001, self.tuning.cursor_settle_ramp_seconds),
            0.0,
            1.0,
        )
        deadzone += (1.0 - deadzone) * settled
        if distance <= 0.25:
            self.last_move_at = now
            return None

        # During a grab, small movement is an intentional drop adjustment;
        # keep temporal smoothing, but do not suppress it as pointing noise.
        if not precise and distance < deadzone:
            deadzone_ratio = max(0.0, (distance - 0.25) / max(0.1, deadzone - 0.25))
            deadzone_weight = deadzone_ratio * deadzone_ratio
        else:
            deadzone_weight = 1.0

        response = clamp(distance / self.tuning.fast_distance_pixels, 0.0, 1.0)
        base_alpha = self.tuning.smoothing_min_alpha + response * (
            self.tuning.smoothing_max_alpha - self.tuning.smoothing_min_alpha
        )
        # Time-corrected exponential decay for consistent dynamics at any refresh rate
        alpha = 1.0 - math.pow(max(0.001, 1.0 - base_alpha), max(0.05, dt / 0.016667))
        alpha = clamp(alpha * deadzone_weight, 0.0, 1.0)

        self.smooth_x += dx * alpha
        self.smooth_y += dy * alpha
        output = (int(round(self.smooth_x)), int(round(self.smooth_y)))
        self.last_move_at = now
        if output == (self.output_x, self.output_y):
            return None
        self.output_x, self.output_y = output
        return output
