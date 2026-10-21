from dataclasses import dataclass
import math
from typing import Iterable
from ..config import HAND_TUNING

PALM_EDGE_LANDMARK_INDICES = (0, 5, 9, 13, 17)
FINGERTIP_EDGE_LANDMARK_INDICES = (4, 8, 12, 16, 20)

@dataclass(frozen=True)
class EdgeQuality:
    palm_near_edge: bool = False
    fingertips_near_edge: bool = False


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


def visible_palm_support(hand_landmarks, margin=0.005, extrapolation=0.30):
    """A cropped wrist/finger must not discard a sufficiently visible palm."""
    try:
        points = hand_landmarks.landmark
        palm = [points[index] for index in PALM_EDGE_LANDMARK_INDICES]
        if not all(math.isfinite(value) for point in palm for value in (point.x, point.y, point.z)):
            return False
        if not all(-extrapolation <= p.x <= 1+extrapolation
                   and -extrapolation <= p.y <= 1+extrapolation for p in palm):
            return False
        visible = [margin <= p.x <= 1-margin and margin <= p.y <= 1-margin for p in palm]
        return sum(visible) >= 3 and sum(visible[1:]) >= 2
    except (AttributeError, IndexError, TypeError, ValueError):
        return False

