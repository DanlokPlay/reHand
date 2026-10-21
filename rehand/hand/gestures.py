from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from ..config import HAND_TUNING, HandTuning
from .gesture_space import spatial_hand
from .visible_contact import visible_contact_measurement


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
    scroll_measured: bool | None = None
    scroll_neutral: bool = False
    pinch_available: bool = True
    scroll_reason: str = ""
    pinch_contact: bool | None = None


class PinchAvailability(str, Enum):
    FULL = "FULL"
    PARTIAL = "PARTIAL"
    UNAVAILABLE = "UNAVAILABLE"


def clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


def distance(point_a, point_b, frame_aspect: float = 1.0) -> float:
    aspect = max(1e-6, float(frame_aspect))
    return math.sqrt(
        ((point_a.x - point_b.x) * aspect) ** 2
        + (point_a.y - point_b.y) ** 2
        + ((getattr(point_a, "z", 0.0) - getattr(point_b, "z", 0.0)) * aspect) ** 2
    )


def hand_scale(hand_landmarks, frame_aspect: float = 1.0) -> float:
    landmarks = hand_landmarks.landmark
    return max(
        0.001,
        distance(landmarks[0], landmarks[9], frame_aspect),
        distance(landmarks[5], landmarks[17], frame_aspect),
    )


PALM_ANCHOR_WEIGHTS = ((0, 0.5), (5, 0.1), (9, 0.3), (13, 0.1))


def tracking_point(hand_landmarks) -> tuple[float, float]:
    control_point = getattr(hand_landmarks, "control_point", None)
    if control_point is not None:
        return float(control_point[0]), float(control_point[1])
    landmarks = hand_landmarks.landmark
    # Nearby knuckles reduce model noise while keeping this point close to
    # the old wrist/middle-knuckle pivot during hand rotation.
    return (
        sum(landmarks[index].x * weight for index, weight in PALM_ANCHOR_WEIGHTS),
        sum(landmarks[index].y * weight for index, weight in PALM_ANCHOR_WEIGHTS),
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


def pinch_metrics(
    hand_landmarks, tuning: HandTuning = HAND_TUNING, frame_aspect: float = 1.0,
):
    landmarks = hand_landmarks.landmark
    pinch_distance = distance(landmarks[4], landmarks[8], frame_aspect)
    # Spatial distance already measures separation in every direction.
    # A camera-axis gate would reject the same shape after a rigid rotation.
    z_delta = (0.0 if getattr(hand_landmarks, 'spatial', False) else
               abs(getattr(landmarks[4], "z", 0.0) - getattr(landmarks[8], "z", 0.0)))
    scale = hand_scale(hand_landmarks, frame_aspect)
    close_distance = max(tuning.pinch_min_close_distance, scale * tuning.pinch_close_scale)
    open_distance = max(tuning.pinch_min_open_distance, scale * tuning.pinch_open_scale)
    return pinch_distance, close_distance, open_distance, z_delta


def pinch_measurement(image, form, frame_aspect, tuning=HAND_TUNING):
    """Use image depth for a facing palm and world geometry for an edge-on palm.

    World fingertips can drift apart in depth even with clear image contact.
    Blend by palm orientation, never by contact, so opening uses the same
    continuous measurement as closing. Both distances use the palm's scale.
    """
    if form is None:
        return pinch_metrics(image, tuning, frame_aspect)
    world_distance, close, opened, _ = pinch_metrics(form, tuning)
    points = form.landmark
    a = tuple(getattr(points[5], axis)-getattr(points[0], axis) for axis in ('x', 'y', 'z'))
    b = tuple(getattr(points[17], axis)-getattr(points[0], axis) for axis in ('x', 'y', 'z'))
    normal = (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
    facing = abs(normal[2])/max(1e-9, math.sqrt(sum(value*value for value in normal)))
    weight = clamp((facing-.35)/.30, 0.0, 1.0)
    weight = weight*weight*(3-2*weight)
    image_distance, _, _, image_z = pinch_metrics(image, tuning, frame_aspect)
    image_distance *= hand_scale(form)/hand_scale(image, frame_aspect)
    return world_distance*(1-weight)+image_distance*weight, close, opened, image_z*weight


def _joint_angle(a, b, c, frame_aspect: float = 1.0) -> float:
    aspect = max(1e-6, float(frame_aspect))
    first = ((a.x - b.x) * aspect, a.y - b.y, (getattr(a, "z", 0.0) - getattr(b, "z", 0.0)) * aspect)
    second = ((c.x - b.x) * aspect, c.y - b.y, (getattr(c, "z", 0.0) - getattr(b, "z", 0.0)) * aspect)
    first_length = math.sqrt(sum(value * value for value in first))
    second_length = math.sqrt(sum(value * value for value in second))
    if first_length <= 1e-6 or second_length <= 1e-6:
        return 0.0
    cosine = sum(x * y for x, y in zip(first, second)) / (first_length * second_length)
    return math.degrees(math.acos(clamp(cosine, -1.0, 1.0)))


def _finger_extended(landmarks, mcp: int, pip: int, tip: int, frame_aspect: float = 1.0) -> bool:
    angle = _joint_angle(landmarks[mcp], landmarks[pip], landmarks[tip], frame_aspect)
    wrist_gain = distance(landmarks[tip], landmarks[0], frame_aspect) / max(
        1e-6, distance(landmarks[pip], landmarks[0], frame_aspect)
    )
    return angle >= 155.0 and wrist_gain >= 1.08


def _finger_folded(landmarks, mcp: int, pip: int, tip: int, frame_aspect: float = 1.0) -> bool:
    angle = _joint_angle(landmarks[mcp], landmarks[pip], landmarks[tip], frame_aspect)
    wrist_gain = distance(landmarks[tip], landmarks[0], frame_aspect) / max(
        1e-6, distance(landmarks[pip], landmarks[0], frame_aspect)
    )
    return angle <= 145.0 or wrist_gain <= 1.03


def recognize_v_gesture(
    hand_landmarks, tuning: HandTuning = HAND_TUNING, frame_aspect: float = 1.0,
) -> bool:
    try:
        landmarks = hand_landmarks.landmark
        scale = hand_scale(hand_landmarks, frame_aspect)
        index_extended = _finger_extended(landmarks, 5, 6, 8, frame_aspect)
        middle_extended = _finger_extended(landmarks, 9, 10, 12, frame_aspect)
        ring_folded = _finger_folded(landmarks, 13, 14, 16, frame_aspect)
        pinky_folded = _finger_folded(landmarks, 17, 18, 20, frame_aspect)
        fingers_separated = distance(landmarks[8], landmarks[12], frame_aspect) >= scale * 0.30
        no_index_pinch = distance(landmarks[4], landmarks[8], frame_aspect) >= scale * 0.52
        no_middle_pinch = distance(landmarks[4], landmarks[12], frame_aspect) >= scale * 0.46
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


def recognize_fist(hand_landmarks, frame_aspect: float = 1.0) -> bool:
    try:
        landmarks = hand_landmarks.landmark
        return all(
            _finger_folded(landmarks, mcp, pip, tip, frame_aspect)
            for mcp, pip, tip in ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20))
        ) and distance(landmarks[4], landmarks[9], frame_aspect) < hand_scale(hand_landmarks, frame_aspect) * 0.95
    except (AttributeError, IndexError, TypeError):
        return False


def recognize_pinch_ready(
    hand_landmarks, tuning: HandTuning = HAND_TUNING, frame_aspect: float = 1.0,
    *, measurement=None,
) -> bool:
    try:
        pinch_distance, close_distance, open_distance, z_delta = (measurement if measurement is not None else
            pinch_metrics(hand_landmarks, tuning, frame_aspect))
        return close_distance * 1.02 < pinch_distance < open_distance and z_delta <= tuning.pinch_z_alignment_max * 1.4
    except (AttributeError, IndexError, TypeError):
        return False


def recognize_pinch_pressed(
    hand_landmarks,
    already_pressed: bool = False,
    dragging: bool = False,
    tuning: HandTuning = HAND_TUNING,
    frame_aspect: float = 1.0,
    drag_release: int = 30,
    *, measurement=None,
) -> bool:
    try:
        pinch_distance, close_distance, open_distance, z_delta = (measurement if measurement is not None else
            pinch_metrics(hand_landmarks, tuning, frame_aspect))
        # A grab is held until the existing full-open boundary. Using the tap
        # boundary here created an ambiguous band that timed out mid-drag.
        if dragging:
            threshold = close_distance + (open_distance-close_distance)*drag_release/100
            return pinch_distance < threshold
        threshold = close_distance * (
            tuning.pinch_release_ratio if already_pressed else tuning.pinch_activate_ratio
        )
        return pinch_distance <= threshold and (
            z_delta <= tuning.pinch_z_alignment_max * 1.6
        )
    except (AttributeError, IndexError, TypeError):
        return False


def recognize_deep_pinch(
    hand_landmarks, tuning: HandTuning = HAND_TUNING, frame_aspect: float = 1.0,
    *, measurement=None,
) -> bool:
    try:
        pinch_distance, close_distance, _, z_delta = (measurement if measurement is not None else
            pinch_metrics(hand_landmarks, tuning, frame_aspect))
        return (
            pinch_distance <= close_distance * 0.62
            and z_delta <= tuning.pinch_z_alignment_max
        )
    except (AttributeError, IndexError, TypeError):
        return False


def recognize_pinch_released(
    hand_landmarks, tuning: HandTuning = HAND_TUNING, frame_aspect: float = 1.0,
    *, already_pressed: bool = False, dragging: bool = False,
    drag_release: int = 30,
    measurement=None,
) -> bool:
    try:
        pinch_distance, close_distance, open_distance, z_delta = (measurement if measurement is not None else
            pinch_metrics(hand_landmarks, tuning, frame_aspect))
        # A tap can finish as soon as the fingers confidently separate beyond
        # the press hysteresis. Dragging keeps the wider release threshold.
        tap_open = (already_pressed and not dragging
                    and pinch_distance > close_distance * tuning.pinch_release_ratio
                    and z_delta <= tuning.pinch_z_alignment_max * 1.4)
        drag_open = dragging and pinch_distance >= close_distance+(open_distance-close_distance)*drag_release/100
        return pinch_distance >= open_distance or tap_open or drag_open
    except (AttributeError, IndexError, TypeError):
        return True


def recognize_middle_pinch(
    hand_landmarks, tuning: HandTuning = HAND_TUNING, frame_aspect: float = 1.0,
) -> bool:
    try:
        landmarks = hand_landmarks.landmark
        threshold = max(tuning.pinch_min_close_distance, hand_scale(hand_landmarks, frame_aspect) * 0.44)
        return distance(landmarks[4], landmarks[12], frame_aspect) <= threshold and distance(
            landmarks[4], landmarks[8], frame_aspect
        ) > threshold * 1.15
    except (AttributeError, IndexError, TypeError):
        return False


def landmarks_visible(hand_landmarks, indices, margin: float = 0.005) -> bool:
    try:
        return all(margin <= hand_landmarks.landmark[index].x <= 1 - margin
                   and margin <= hand_landmarks.landmark[index].y <= 1 - margin
                   for index in indices)
    except (AttributeError, IndexError, TypeError):
        return False


SCROLL_POINTS = (0, 2, 3, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20)
V_POINTS = (0, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20)


def folded_fingers(hand_landmarks, frame_aspect: float = 1.0) -> bool:
    return all(_finger_folded(hand_landmarks.landmark, mcp, pip, tip, frame_aspect)
               for mcp, pip, tip in ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)))


def recognize_scroll(hand_landmarks, frame_aspect: float = 1.0, form=None) -> Optional[str]:
    try:
        landmarks = hand_landmarks.landmark
        if not landmarks_visible(hand_landmarks, SCROLL_POINTS) or not folded_fingers(
                form if form is not None else hand_landmarks, 1.0 if form is not None else frame_aspect):
            return None
        thumb_tip, thumb_base = landmarks[4], landmarks[2]
        aspect = max(1e-6, float(frame_aspect))
        thumb_x = (thumb_tip.x - thumb_base.x) * aspect
        thumb_y = thumb_tip.y - thumb_base.y
        threshold = hand_scale(hand_landmarks, frame_aspect) * 0.24
        if abs(thumb_y) < threshold or abs(thumb_y) < abs(thumb_x) * 0.75:
            return None
        return "scroll_up" if thumb_y < 0 else "scroll_down"
    except (AttributeError, IndexError, TypeError):
        return None


def observe_gestures(
    hand_landmarks,
    already_pressed: bool = False,
    dragging: bool = False,
    tuning: HandTuning = HAND_TUNING,
    frame_aspect: float = 1.0,
    drag_release: int = 30,
    world_landmarks=None,
    visible_contact: bool = False,
) -> GestureObservation:
    form = spatial_hand(world_landmarks)
    geometry = form if form is not None else hand_landmarks
    aspect = 1.0 if form is not None else frame_aspect
    pinch = (visible_contact_measurement(hand_landmarks, frame_aspect) if visible_contact else
             pinch_measurement(hand_landmarks, form, frame_aspect, tuning))
    available = pinch is not None and pinch_availability(hand_landmarks) == PinchAvailability.FULL
    if pinch is None:
        pinch = (math.inf, .28, .68, 0.0)
    scroll_visible = landmarks_visible(hand_landmarks, SCROLL_POINTS)
    folded = folded_fingers(geometry, aspect)
    direction = recognize_scroll(hand_landmarks, frame_aspect, form)
    return GestureObservation(
        fist=recognize_fist(geometry, aspect),
        pinch_ready=available and recognize_pinch_ready(geometry, tuning, aspect, measurement=pinch),
        pinch_pressed=available and recognize_pinch_pressed(
            geometry, already_pressed, dragging, tuning, aspect, drag_release, measurement=pinch
        ),
        pinch_contact=available and recognize_pinch_pressed(
            geometry, tuning=tuning, frame_aspect=aspect, measurement=pinch
        ),
        pinch_deep=available and recognize_deep_pinch(geometry, tuning, aspect, measurement=pinch),
        pinch_released=available and recognize_pinch_released(
            geometry, tuning, aspect,
            already_pressed=already_pressed, dragging=dragging,
            drag_release=drag_release,
            measurement=pinch,
        ),
        middle_pinch=recognize_middle_pinch(geometry, tuning, aspect),
        scroll_direction=direction,
        v_sign=landmarks_visible(hand_landmarks, V_POINTS) and recognize_v_gesture(geometry, tuning, aspect),
        pinch_available=available,
        scroll_neutral=scroll_visible and not folded,
        scroll_reason=("Рука у края" if not scroll_visible else "Согните четыре пальца" if not folded
                       else "Направление большого пальца не определено" if not direction else ""),
    )
