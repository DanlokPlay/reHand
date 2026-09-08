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


def inside_zone(hand_landmarks, points: Iterable[tuple[float, float]]) -> bool:
    left, right, top, bottom = zone_bounds(points)
    x, y = tracking_point(hand_landmarks)
    return left <= x <= right and top <= y <= bottom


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
        self.last_seen_at = 0.0

    def reset(self) -> None:
        self.last_position = None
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
        candidates: list[TrackedHand] = []
        for index, landmarks in enumerate(hands or ()):
            handedness = handedness_values[index] if index < len(handedness_values) else None
            score = detection_score(handedness)
            if score < self.tuning.minimum_detection_score:
                continue
            if not inside_zone(landmarks, self.work_zone):
                continue
            if hand_over_face(landmarks, face_boxes, self.tuning):
                continue
            palm_x, palm_y = tracking_point(landmarks)
            candidates.append(
                TrackedHand(
                    landmarks=landmarks,
                    handedness=handedness_label(handedness),
                    confidence=score,
                    palm_x=palm_x,
                    palm_y=palm_y,
                )
            )

        if not candidates:
            if now - self.last_seen_at >= self.tuning.gesture_recovery_delay:
                self.last_position = None
            return None

        if self.last_position is None:
            selected = max(candidates, key=lambda candidate: candidate.confidence)
        else:
            previous_x, previous_y = self.last_position
            selected = min(
                candidates,
                key=lambda candidate: math.hypot(
                    candidate.palm_x - previous_x, candidate.palm_y - previous_y
                ),
            )
        self.last_position = (selected.palm_x, selected.palm_y)
        self.last_seen_at = now
        return selected
