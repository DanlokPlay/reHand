from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, replace
from types import SimpleNamespace

from ..config import TRACKING_TUNING, TrackingTuning
from .optical_flow import FlowEstimate


@dataclass(frozen=True)
class PalmObservation:
    timestamp: float
    x: float
    y: float
    scale: float
    landmarks: object | None = None
    confidence: float = 1.0
    palm_safe: bool = True
    fingertips_safe: bool = True
    reanchor_required: bool = False
    half_width: float = 0.0
    half_height: float = 0.0


@dataclass(frozen=True)
class FlowTransform:
    start_timestamp: float
    end_timestamp: float
    dx: float
    dy: float
    scale_ratio: float
    reliable: bool


@dataclass(frozen=True)
class FusionUpdate:
    pose: PalmObservation | None
    reliable: bool
    hold_required: bool = False
    correction_palms: float = 0.0


def transform_landmarks(
    hand_landmarks,
    source_x: float,
    source_y: float,
    source_scale: float,
    target_x: float,
    target_y: float,
    target_scale: float,
):
    """Translate and uniformly scale all 21 landmarks with their palm anchor."""
    if hand_landmarks is None:
        return None
    ratio = target_scale / max(1e-6, source_scale)
    try:
        points = [
            SimpleNamespace(
                x=target_x + (float(point.x) - source_x) * ratio,
                y=target_y + (float(point.y) - source_y) * ratio,
                z=float(getattr(point, "z", 0.0)) * ratio,
            )
            for point in hand_landmarks.landmark
        ]
    except (AttributeError, TypeError, ValueError):
        return hand_landmarks
    return SimpleNamespace(landmark=points)


class TimestampedTransformHistory:
    def __init__(self, window_seconds: float = TRACKING_TUNING.history_seconds) -> None:
        self.window_seconds = max(TRACKING_TUNING.lost_after, float(window_seconds))
        self.transforms: deque[FlowTransform] = deque()

    def reset(self) -> None:
        self.transforms.clear()

    def append(self, transform: FlowTransform) -> None:
        if transform.end_timestamp <= transform.start_timestamp:
            return
        self.transforms.append(transform)
        cutoff = transform.end_timestamp - self.window_seconds
        while self.transforms and self.transforms[0].end_timestamp < cutoff:
            self.transforms.popleft()

    def propagate(self, observation: PalmObservation, target_timestamp: float) -> PalmObservation | None:
        x, y, scale = observation.x, observation.y, observation.scale
        reached = observation.timestamp
        for transform in self.transforms:
            if transform.end_timestamp <= observation.timestamp:
                continue
            if transform.end_timestamp > target_timestamp:
                break
            if not transform.reliable:
                return None
            x += transform.dx
            y += transform.dy
            scale *= transform.scale_ratio
            reached = transform.end_timestamp
        if reached + 1e-6 < target_timestamp:
            return None
        ratio = scale / max(1e-6, observation.scale)
        return replace(
            observation,
            timestamp=target_timestamp,
            x=x,
            y=y,
            scale=scale,
            landmarks=transform_landmarks(
                observation.landmarks,
                observation.x,
                observation.y,
                observation.scale,
                x,
                y,
                scale,
            ),
            half_width=observation.half_width * ratio,
            half_height=observation.half_height * ratio,
        )


class TrackingFusion:
    def __init__(self, tuning: TrackingTuning = TRACKING_TUNING) -> None:
        self.tuning = tuning
        self.history = TimestampedTransformHistory(tuning.history_seconds)
        self.current: PalmObservation | None = None
        self.last_flow_timestamp: float | None = None
        self._correction_x = 0.0
        self._correction_y = 0.0
        self._correction_remaining = 0.0

    def reset(self) -> None:
        self.history.reset()
        self.current = None
        self.last_flow_timestamp = None
        self._correction_x = 0.0
        self._correction_y = 0.0
        self._correction_remaining = 0.0

    def _apply_correction(self, dt: float) -> tuple[float, float]:
        if self._correction_remaining <= 0.0:
            return 0.0, 0.0
        portion = min(1.0, dt / max(1e-6, self._correction_remaining))
        dx = self._correction_x * portion
        dy = self._correction_y * portion
        self._correction_x -= dx
        self._correction_y -= dy
        self._correction_remaining = max(0.0, self._correction_remaining - dt)
        return dx, dy

    def apply_flow(self, estimate: FlowEstimate) -> FusionUpdate:
        start = self.last_flow_timestamp
        self.last_flow_timestamp = estimate.timestamp
        if start is not None:
            self.history.append(
                FlowTransform(
                    start,
                    estimate.timestamp,
                    estimate.dx,
                    estimate.dy,
                    estimate.scale_ratio,
                    estimate.reliable,
                )
            )
        if self.current is None or not estimate.reliable:
            return FusionUpdate(self.current, False, hold_required=self.current is not None)
        dt = (
            0.0
            if start is None
            else max(0.0, min(0.1, estimate.timestamp - start))
        )
        correction_x, correction_y = self._apply_correction(dt)
        previous = self.current
        target_x = previous.x + estimate.dx + correction_x
        target_y = previous.y + estimate.dy + correction_y
        target_scale = previous.scale * estimate.scale_ratio
        self.current = replace(
            previous,
            timestamp=estimate.timestamp,
            x=target_x,
            y=target_y,
            scale=target_scale,
            landmarks=transform_landmarks(
                previous.landmarks,
                previous.x,
                previous.y,
                previous.scale,
                target_x,
                target_y,
                target_scale,
            ),
            half_width=previous.half_width * estimate.scale_ratio,
            half_height=previous.half_height * estimate.scale_ratio,
        )
        return FusionUpdate(self.current, True)

    def accept_landmark(
        self,
        observation: PalmObservation,
        target_timestamp: float | None = None,
    ) -> FusionUpdate:
        target_timestamp = (
            observation.timestamp
            if target_timestamp is None
            else float(target_timestamp)
        )
        if self.current is None:
            self.current = replace(observation, timestamp=target_timestamp)
            self.last_flow_timestamp = target_timestamp
            return FusionUpdate(self.current, True)

        propagated = observation
        if target_timestamp > observation.timestamp:
            propagated = self.history.propagate(observation, target_timestamp)
            if propagated is None:
                self.current = replace(observation, timestamp=target_timestamp)
                self._correction_x = 0.0
                self._correction_y = 0.0
                self._correction_remaining = 0.0
                return FusionUpdate(self.current, False, hold_required=True)

        scale = max(1e-6, (self.current.scale + propagated.scale) * 0.5)
        correction_x = propagated.x - self.current.x
        correction_y = propagated.y - self.current.y
        correction_palms = math.hypot(correction_x, correction_y) / scale
        if correction_palms > self.tuning.fusion_max_correction_palms:
            self.current = propagated
            self._correction_x = 0.0
            self._correction_y = 0.0
            self._correction_remaining = 0.0
            return FusionUpdate(
                self.current,
                False,
                hold_required=True,
                correction_palms=correction_palms,
            )

        self._correction_x += correction_x
        self._correction_y += correction_y
        self._correction_remaining = self.tuning.fusion_correction_seconds
        aligned_landmarks = transform_landmarks(
            propagated.landmarks,
            propagated.x,
            propagated.y,
            propagated.scale,
            self.current.x,
            self.current.y,
            self.current.scale,
        )
        dimension_ratio = self.current.scale / max(1e-6, propagated.scale)
        self.current = replace(
            self.current,
            landmarks=aligned_landmarks,
            confidence=observation.confidence,
            palm_safe=observation.palm_safe,
            fingertips_safe=observation.fingertips_safe,
            half_width=propagated.half_width * dimension_ratio,
            half_height=propagated.half_height * dimension_ratio,
        )
        return FusionUpdate(
            self.current,
            True,
            correction_palms=correction_palms,
        )
