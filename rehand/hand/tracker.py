from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Iterable, Optional

from ..config import HAND_TUNING, HandTuning
from .gestures import tracking_point


@dataclass(frozen=True)
class TrackedHand:
    landmarks: object
    handedness: str
    confidence: float
    palm_x: float
    palm_y: float
    palm_near_edge: bool = False
    fingertips_near_edge: bool = False

    @property
    def near_frame_edge(self) -> bool:
        return self.palm_near_edge or self.fingertips_near_edge


@dataclass(frozen=True)
class EdgeQuality:
    palm_near_edge: bool = False
    fingertips_near_edge: bool = False


def detection_score(handedness) -> float:
    try:
        return float(handedness.classification[0].score)
    except (AttributeError, IndexError, TypeError, ValueError):
        return 1.0


def handedness_label(handedness) -> str:
    try:
        return str(handedness.classification[0].label)
    except (AttributeError, IndexError, TypeError):
        return ""


def zone_bounds(points: Iterable[tuple[float, float]]) -> tuple[float, float, float, float]:
    points = tuple(points)
    return (
        min(point[0] for point in points),
        max(point[0] for point in points),
        min(point[1] for point in points),
        max(point[1] for point in points),
    )


def inside_zone(
    hand_landmarks,
    points: Iterable[tuple[float, float]],
    margin: float = 0.0,
) -> bool:
    left, right, top, bottom = zone_bounds(points)
    x, y = tracking_point(hand_landmarks)
    return (
        left - margin <= x <= right + margin
        and top - margin <= y <= bottom + margin
    )


PALM_EDGE_LANDMARK_INDICES = (0, 5, 9, 13, 17)
FINGERTIP_EDGE_LANDMARK_INDICES = (4, 8, 12, 16, 20)


def _indices_near_edge(landmarks, indices, margin: float) -> bool:
    return any(
        point.x <= margin
        or point.x >= 1.0 - margin
        or point.y <= margin
        or point.y >= 1.0 - margin
        for point in (landmarks[index] for index in indices)
    )


def edge_quality(
    hand_landmarks,
    margin: float = HAND_TUNING.physical_edge_margin,
) -> EdgeQuality:
    try:
        landmarks = hand_landmarks.landmark
        return EdgeQuality(
            palm_near_edge=_indices_near_edge(
                landmarks, PALM_EDGE_LANDMARK_INDICES, margin
            ),
            fingertips_near_edge=_indices_near_edge(
                landmarks, FINGERTIP_EDGE_LANDMARK_INDICES, margin
            ),
        )
    except (AttributeError, IndexError, TypeError):
        return EdgeQuality(True, True)


def near_physical_edge(
    hand_landmarks,
    margin: float = HAND_TUNING.physical_edge_margin,
) -> bool:
    quality = edge_quality(hand_landmarks, margin)
    return quality.palm_near_edge or quality.fingertips_near_edge


class EdgeStabilityGate:
    def __init__(self, recovery_seconds: float = HAND_TUNING.edge_recovery_seconds) -> None:
        self.recovery_seconds = recovery_seconds
        self.blocked = False
        self.safe_since: Optional[float] = None

    def reset(self) -> None:
        self.blocked = False
        self.safe_since = None

    def update(self, near_edge: bool, now: Optional[float] = None) -> bool:
        now = time.monotonic() if now is None else now
        if near_edge:
            self.blocked = True
            self.safe_since = None
            return False
        if not self.blocked:
            return True
        if self.safe_since is None:
            self.safe_since = now
            return False
        if now - self.safe_since < self.recovery_seconds:
            return False
        self.blocked = False
        self.safe_since = None
        return True


def face_exclusion_boxes(face_results, tuning: HandTuning = HAND_TUNING):
    boxes = []
    if not face_results or not face_results.multi_face_landmarks:
        return boxes
    for face_landmarks in face_results.multi_face_landmarks:
        xs = [landmark.x for landmark in face_landmarks.landmark]
        ys = [landmark.y for landmark in face_landmarks.landmark]
        if xs and ys:
            boxes.append(
                (
                    max(0.0, min(xs) - tuning.face_padding_x),
                    min(1.0, max(xs) + tuning.face_padding_x),
                    max(0.0, min(ys) - tuning.face_padding_y),
                    min(1.0, max(ys) + tuning.face_padding_y),
                )
            )
    return boxes


def hand_over_face(hand_landmarks, boxes, tuning: HandTuning = HAND_TUNING) -> bool:
    if not boxes:
        return False
    landmarks = hand_landmarks.landmark
    palm_x, palm_y = tracking_point(hand_landmarks)
    for left, right, top, bottom in boxes:
        def inside(point) -> bool:
            return left <= point.x <= right and top <= point.y <= bottom

        inside_count = sum(1 for landmark in landmarks if inside(landmark))
        fingertips_inside = sum(1 for index in (4, 8, 12, 16, 20) if inside(landmarks[index]))
        palm_inside = left <= palm_x <= right and top <= palm_y <= bottom
        if (
            inside(landmarks[0])
            and palm_inside
            and fingertips_inside >= 4
            and inside_count / len(landmarks) >= tuning.face_overlap_ratio
        ):
            return True
    return False


class StableHandSelector:
    def __init__(
        self,
        work_zone: Iterable[tuple[float, float]],
        tuning: HandTuning = HAND_TUNING,
    ) -> None:
        self.work_zone = tuple(work_zone)
        self.tuning = tuning
        self.last_position: Optional[tuple[float, float]] = None
        self.velocity = (0.0, 0.0)
        self.last_seen_at = 0.0

    def reset(self) -> None:
        self.last_position = None
        self.velocity = (0.0, 0.0)
        self.last_seen_at = 0.0

    def select(
        self,
        hands: Iterable[object],
        handedness_values: Iterable[object] = (),
        face_boxes=(),
        now: Optional[float] = None,
    ) -> Optional[TrackedHand]:
        now = time.monotonic() if now is None else now
        handedness_values = tuple(handedness_values or ())
        has_memory = (
            self.last_position is not None
            and now - self.last_seen_at <= self.tuning.hand_memory_seconds
        )
        candidates: list[TrackedHand] = []
        for index, landmarks in enumerate(hands or ()):
            handedness = handedness_values[index] if index < len(handedness_values) else None
            score = detection_score(handedness)
            if score < self.tuning.minimum_detection_score:
                continue
            zone_margin = self.tuning.zone_hysteresis if has_memory else 0.0
            if not inside_zone(landmarks, self.work_zone, zone_margin):
                continue
            if hand_over_face(landmarks, face_boxes, self.tuning):
                continue
            palm_x, palm_y = tracking_point(landmarks)
            quality = edge_quality(landmarks, self.tuning.physical_edge_margin)
            candidates.append(
                TrackedHand(
                    landmarks=landmarks,
                    handedness=handedness_label(handedness),
                    confidence=score,
                    palm_x=palm_x,
                    palm_y=palm_y,
                    palm_near_edge=quality.palm_near_edge,
                    fingertips_near_edge=quality.fingertips_near_edge,
                )
            )

        if not candidates:
            if now - self.last_seen_at > self.tuning.hand_memory_seconds:
                self.reset()
            return None

        if not has_memory or self.last_position is None:
            selected = max(candidates, key=lambda candidate: candidate.confidence)
        else:
            previous_x, previous_y = self.last_position
            elapsed = max(0.0, min(self.tuning.hand_memory_seconds, now - self.last_seen_at))
            predicted_x = previous_x + self.velocity[0] * elapsed
            predicted_y = previous_y + self.velocity[1] * elapsed
            selected = min(
                candidates,
                key=lambda candidate: math.hypot(
                    candidate.palm_x - predicted_x, candidate.palm_y - predicted_y
                ),
            )
        if self.last_position is not None:
            elapsed = max(1e-3, now - self.last_seen_at)
            measured_vx = (selected.palm_x - self.last_position[0]) / elapsed
            measured_vy = (selected.palm_y - self.last_position[1]) / elapsed
            speed = math.hypot(measured_vx, measured_vy)
            if speed > 3.0:
                measured_vx *= 3.0 / speed
                measured_vy *= 3.0 / speed
            self.velocity = (
                self.velocity[0] * 0.65 + measured_vx * 0.35,
                self.velocity[1] * 0.65 + measured_vy * 0.35,
            )
        else:
            self.velocity = (0.0, 0.0)
        self.last_position = (selected.palm_x, selected.palm_y)
        self.last_seen_at = now
        return selected
