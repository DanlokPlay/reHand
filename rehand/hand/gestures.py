from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from ..config import HAND_TUNING, HandTuning


@dataclass(frozen=True)
class GestureObservation:
    fist: bool = False
    pinch_ready: bool = False
    pinch_pressed: bool = False
    pinch_released: bool = True
    middle_pinch: bool = False
    scroll_direction: Optional[str] = None
    v_sign: bool = False


def clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


def update_confidence(
    value: float,
    active: bool,
    dt: float,
    rise_time: float = 0.08,
    fall_time: float = 0.16,
) -> float:
    rate = 1.0 / max(0.001, rise_time if active else fall_time)
    value += dt * rate if active else -dt * rate
    return clamp(value, 0.0, 1.0)


def distance(point_a, point_b) -> float:
    return math.sqrt(
        (point_a.x - point_b.x) ** 2
        + (point_a.y - point_b.y) ** 2
        + (getattr(point_a, "z", 0.0) - getattr(point_b, "z", 0.0)) ** 2
    )


def hand_scale(hand_landmarks) -> float:
    landmarks = hand_landmarks.landmark
    return max(0.001, distance(landmarks[0], landmarks[9]), distance(landmarks[5], landmarks[17]))


def tracking_point(hand_landmarks) -> tuple[float, float]:
    landmarks = hand_landmarks.landmark
    return (
        (landmarks[0].x + landmarks[9].x) / 2.0,
        (landmarks[0].y + landmarks[9].y) / 2.0,
    )


def pinch_metrics(hand_landmarks, tuning: HandTuning = HAND_TUNING):
    landmarks = hand_landmarks.landmark
    pinch_distance = distance(landmarks[4], landmarks[8])
    z_delta = abs(getattr(landmarks[4], "z", 0.0) - getattr(landmarks[8], "z", 0.0))
    scale = hand_scale(hand_landmarks)
    close_distance = max(tuning.pinch_min_close_distance, scale * tuning.pinch_close_scale)
    open_distance = max(tuning.pinch_min_open_distance, scale * tuning.pinch_open_scale)
    return pinch_distance, close_distance, open_distance, z_delta


def _joint_angle(a, b, c) -> float:
    first = (a.x - b.x, a.y - b.y, getattr(a, "z", 0.0) - getattr(b, "z", 0.0))
    second = (c.x - b.x, c.y - b.y, getattr(c, "z", 0.0) - getattr(b, "z", 0.0))
    first_length = math.sqrt(sum(value * value for value in first))
    second_length = math.sqrt(sum(value * value for value in second))
    if first_length <= 1e-6 or second_length <= 1e-6:
        return 0.0
    cosine = sum(x * y for x, y in zip(first, second)) / (first_length * second_length)
    return math.degrees(math.acos(clamp(cosine, -1.0, 1.0)))


def _finger_extended(landmarks, mcp: int, pip: int, tip: int) -> bool:
    angle = _joint_angle(landmarks[mcp], landmarks[pip], landmarks[tip])
    wrist_gain = distance(landmarks[tip], landmarks[0]) / max(
        1e-6, distance(landmarks[pip], landmarks[0])
    )
    return angle >= 155.0 and wrist_gain >= 1.08


def _finger_folded(landmarks, mcp: int, pip: int, tip: int) -> bool:
    angle = _joint_angle(landmarks[mcp], landmarks[pip], landmarks[tip])
    wrist_gain = distance(landmarks[tip], landmarks[0]) / max(
        1e-6, distance(landmarks[pip], landmarks[0])
    )
    return angle <= 145.0 or wrist_gain <= 1.03


def recognize_v_gesture(hand_landmarks, tuning: HandTuning = HAND_TUNING) -> bool:
    try:
        landmarks = hand_landmarks.landmark
        scale = hand_scale(hand_landmarks)
        index_extended = _finger_extended(landmarks, 5, 6, 8)
        middle_extended = _finger_extended(landmarks, 9, 10, 12)
        ring_folded = _finger_folded(landmarks, 13, 14, 16)
        pinky_folded = _finger_folded(landmarks, 17, 18, 20)
        fingers_separated = distance(landmarks[8], landmarks[12]) >= scale * 0.30
        no_index_pinch = distance(landmarks[4], landmarks[8]) >= scale * 0.52
        no_middle_pinch = distance(landmarks[4], landmarks[12]) >= scale * 0.46
        return (
            index_extended
            and middle_extended
            and ring_folded
            and pinky_folded
            and fingers_separated
            and no_index_pinch
            and no_middle_pinch
        )
    except (AttributeError, IndexError, TypeError):
        return False


def recognize_fist(hand_landmarks) -> bool:
    try:
        landmarks = hand_landmarks.landmark
        return all(
            _finger_folded(landmarks, mcp, pip, tip)
            for mcp, pip, tip in ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20))
        ) and distance(landmarks[4], landmarks[9]) < hand_scale(hand_landmarks) * 0.95
    except (AttributeError, IndexError, TypeError):
        return False


def recognize_pinch_ready(hand_landmarks, tuning: HandTuning = HAND_TUNING) -> bool:
    try:
        pinch_distance, close_distance, open_distance, z_delta = pinch_metrics(
            hand_landmarks, tuning
        )
        return close_distance * 1.02 < pinch_distance < open_distance and z_delta <= tuning.pinch_z_alignment_max * 1.4
    except (AttributeError, IndexError, TypeError):
        return False


def recognize_pinch_pressed(
    hand_landmarks,
    already_pressed: bool = False,
    dragging: bool = False,
    tuning: HandTuning = HAND_TUNING,
) -> bool:
    try:
        pinch_distance, close_distance, _, z_delta = pinch_metrics(hand_landmarks, tuning)
        threshold = close_distance * (
            tuning.pinch_release_ratio if already_pressed or dragging else tuning.pinch_activate_ratio
        )
        return pinch_distance <= threshold and (
            dragging or z_delta <= tuning.pinch_z_alignment_max * 1.6
        )
    except (AttributeError, IndexError, TypeError):
        return False


def recognize_pinch_released(hand_landmarks, tuning: HandTuning = HAND_TUNING) -> bool:
    try:
        pinch_distance, _, open_distance, _ = pinch_metrics(hand_landmarks, tuning)
        return pinch_distance >= open_distance
    except (AttributeError, IndexError, TypeError):
        return True


def recognize_middle_pinch(hand_landmarks, tuning: HandTuning = HAND_TUNING) -> bool:
    try:
        landmarks = hand_landmarks.landmark
        threshold = max(tuning.pinch_min_close_distance, hand_scale(hand_landmarks) * 0.44)
        return distance(landmarks[4], landmarks[12]) <= threshold and distance(
            landmarks[4], landmarks[8]
        ) > threshold * 1.15
    except (AttributeError, IndexError, TypeError):
        return False


def recognize_scroll(hand_landmarks) -> Optional[str]:
    try:
        landmarks = hand_landmarks.landmark
        if not all(
            _finger_folded(landmarks, mcp, pip, tip)
            for mcp, pip, tip in ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20))
        ):
            return None
        thumb_tip, thumb_base = landmarks[4], landmarks[2]
        thumb_dx = abs(thumb_tip.x - thumb_base.x)
        thumb_dy = thumb_tip.y - thumb_base.y
        if abs(thumb_dy) < 0.045 or abs(thumb_dy) < thumb_dx * 0.55:
            return None
        if thumb_dy < -0.065:
            return "scroll_up"
        if thumb_dy > 0.065:
            return "scroll_down"
        return None
    except (AttributeError, IndexError, TypeError):
        return None


def observe_gestures(
    hand_landmarks,
    already_pressed: bool = False,
    dragging: bool = False,
    tuning: HandTuning = HAND_TUNING,
) -> GestureObservation:
    return GestureObservation(
        fist=recognize_fist(hand_landmarks),
        pinch_ready=recognize_pinch_ready(hand_landmarks, tuning),
        pinch_pressed=recognize_pinch_pressed(
            hand_landmarks, already_pressed, dragging, tuning
        ),
        pinch_released=recognize_pinch_released(hand_landmarks, tuning),
        middle_pinch=recognize_middle_pinch(hand_landmarks, tuning),
        scroll_direction=recognize_scroll(hand_landmarks),
        v_sign=recognize_v_gesture(hand_landmarks, tuning),
    )
