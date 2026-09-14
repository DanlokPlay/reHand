from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from ..config import HAND_TUNING, HandTuning


@dataclass(frozen=True)
class GestureObservation:
    fist: bool = False
    pinch_ready: bool = False
    pinch_pressed: bool = False
    pinch_deep: bool = False
    pinch_released: bool = True
    middle_pinch: bool = False
    scroll_direction: Optional[str] = None
    v_sign: bool = False


class PinchAvailability(str, Enum):
    FULL = "FULL"
    PARTIAL = "PARTIAL"
    UNAVAILABLE = "UNAVAILABLE"


class _TemporalSignal:
    def __init__(
        self,
        activation_seconds: float,
        release_seconds: float,
        dropout_grace: float = 0.045,
    ) -> None:
        self.activation_seconds = activation_seconds
        self.release_seconds = release_seconds
        self.dropout_grace = dropout_grace
        self.state = False
        self.active_since: Optional[float] = None
        self.inactive_since: Optional[float] = None

    def reset(self) -> None:
        self.state = False
        self.active_since = None
        self.inactive_since = None

    def update(self, active: bool, now: float) -> bool:
        if active:
            if self.inactive_since is not None:
                if now - self.inactive_since > self.dropout_grace and not self.state:
                    self.active_since = now
                self.inactive_since = None
            if self.active_since is None:
                self.active_since = now
            if not self.state and now - self.active_since >= self.activation_seconds:
                self.state = True
            return self.state

        if self.inactive_since is None:
            self.inactive_since = now
        if self.state:
            if now - self.inactive_since >= self.release_seconds:
                self.state = False
                self.active_since = None
        elif now - self.inactive_since > self.dropout_grace:
            self.active_since = None
        return self.state


class GestureHistory:
    """Time-based gesture memory that rejects one-frame activations and dropouts."""

    def __init__(
        self,
        history_seconds: float = HAND_TUNING.gesture_history_seconds,
    ) -> None:
        self.history_seconds = history_seconds
        self.samples: deque[tuple[float, GestureObservation]] = deque()
        self._signals = {
            "fist": _TemporalSignal(0.05, 0.06),
            "pinch_ready": _TemporalSignal(0.025, 0.05),
            "pinch_pressed": _TemporalSignal(0.035, 0.045),
            "middle_pinch": _TemporalSignal(0.05, 0.06),
            "scroll_up": _TemporalSignal(0.05, 0.06),
            "scroll_down": _TemporalSignal(0.05, 0.06),
            "v_sign": _TemporalSignal(0.05, 0.08),
        }

    def reset(self) -> None:
        self.samples.clear()
        for signal in self._signals.values():
            signal.reset()

    def update(
        self,
        observation: GestureObservation,
        now: Optional[float] = None,
    ) -> GestureObservation:
        now = time.monotonic() if now is None else now
        self.samples.append((now, observation))
        cutoff = now - self.history_seconds
        while self.samples and self.samples[0][0] < cutoff:
            self.samples.popleft()

        fist = self._signals["fist"].update(observation.fist, now)
        pinch_ready = self._signals["pinch_ready"].update(observation.pinch_ready, now)
        pinch_pressed = self._signals["pinch_pressed"].update(
            observation.pinch_pressed, now
        )
        middle_pinch = self._signals["middle_pinch"].update(
            observation.middle_pinch, now
        )
        scroll_up = self._signals["scroll_up"].update(
            observation.scroll_direction == "scroll_up", now
        )
        scroll_down = self._signals["scroll_down"].update(
            observation.scroll_direction == "scroll_down", now
        )
        v_sign = self._signals["v_sign"].update(observation.v_sign, now)
        return GestureObservation(
            fist=fist,
            pinch_ready=pinch_ready,
            pinch_pressed=pinch_pressed,
            pinch_deep=observation.pinch_deep and pinch_pressed,
            pinch_released=not pinch_pressed,
            middle_pinch=middle_pinch,
            scroll_direction=(
                "scroll_up" if scroll_up else "scroll_down" if scroll_down else None
            ),
            v_sign=v_sign,
        )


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


def pinch_availability(
    hand_landmarks,
    full_margin: float = HAND_TUNING.physical_edge_margin,
    partial_tolerance: float = HAND_TUNING.gesture_partial_tolerance,
) -> PinchAvailability:
    """Classify thumb/index visibility without involving unrelated fingertips."""
    try:
        landmarks = hand_landmarks.landmark
        chain = tuple(landmarks[index] for index in (3, 4, 7, 8))
        inside_full = all(
            full_margin <= float(point.x) <= 1.0 - full_margin
            and full_margin <= float(point.y) <= 1.0 - full_margin
            for point in chain
        )
        if inside_full:
            return PinchAvailability.FULL
        inside_partial = all(
            -partial_tolerance <= float(point.x) <= 1.0 + partial_tolerance
            and -partial_tolerance <= float(point.y) <= 1.0 + partial_tolerance
            for point in chain
        )
        return (
            PinchAvailability.PARTIAL
            if inside_partial
            else PinchAvailability.UNAVAILABLE
        )
    except (AttributeError, IndexError, TypeError, ValueError):
        return PinchAvailability.UNAVAILABLE


def pinch_landmarks_visible(hand_landmarks, tolerance: float = 0.05) -> bool:
    """Compatibility wrapper for callers that only need a boolean."""
    try:
        landmarks = hand_landmarks.landmark
        return all(
            -tolerance <= float(landmarks[index].x) <= 1.0 + tolerance
            and -tolerance <= float(landmarks[index].y) <= 1.0 + tolerance
            for index in (3, 4, 7, 8)
        )
    except (AttributeError, IndexError, TypeError, ValueError):
        return False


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


def recognize_deep_pinch(hand_landmarks, tuning: HandTuning = HAND_TUNING) -> bool:
    try:
        pinch_distance, close_distance, _, z_delta = pinch_metrics(hand_landmarks, tuning)
        return (
            pinch_distance <= close_distance * 0.62
            and z_delta <= tuning.pinch_z_alignment_max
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
        pinch_deep=recognize_deep_pinch(hand_landmarks, tuning),
        pinch_released=recognize_pinch_released(hand_landmarks, tuning),
        middle_pinch=recognize_middle_pinch(hand_landmarks, tuning),
        scroll_direction=recognize_scroll(hand_landmarks),
        v_sign=recognize_v_gesture(hand_landmarks, tuning),
    )
