from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Point:
    x: float
    y: float
    z: float = 0.0


class Landmarks:
    def __init__(self, points):
        self.landmark = points


def v_hand() -> Landmarks:
    points = [Point(0.5, 0.65) for _ in range(21)]
    points[0] = Point(0.52, 0.82)
    points[1] = Point(0.43, 0.69)
    points[2] = Point(0.38, 0.61)
    points[3] = Point(0.34, 0.55)
    points[4] = Point(0.31, 0.51)
    points[5] = Point(0.45, 0.62)
    points[6] = Point(0.44, 0.48)
    points[7] = Point(0.43, 0.35)
    points[8] = Point(0.42, 0.22)
    points[9] = Point(0.54, 0.61)
    points[10] = Point(0.55, 0.45)
    points[11] = Point(0.56, 0.31)
    points[12] = Point(0.57, 0.17)
    points[13] = Point(0.61, 0.63)
    points[14] = Point(0.63, 0.54)
    points[15] = Point(0.64, 0.59)
    points[16] = Point(0.62, 0.68)
    points[17] = Point(0.68, 0.66)
    points[18] = Point(0.70, 0.58)
    points[19] = Point(0.71, 0.64)
    points[20] = Point(0.69, 0.72)
    return Landmarks(points)


def translated(hand: Landmarks, dx: float, dy: float = 0.0) -> Landmarks:
    return Landmarks([Point(point.x + dx, point.y + dy, point.z) for point in hand.landmark])


class Classification:
    def __init__(self, score=0.95, label="Right"):
        self.score = score
        self.label = label


class Handedness:
    def __init__(self, score=0.95, label="Right"):
        self.classification = [Classification(score, label)]
