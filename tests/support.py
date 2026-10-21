from __future__ import annotations
import math
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Iterable
import numpy as np
from rehand.hand.landmarker import LandmarkPacket, LandmarkedHand

ACTION_TYPES = {"left_down", "left_up", "click", "double_click", "scroll"}

def finite(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name}: ожидается число")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name}: число должно быть конечным")
    return number


def dimensions(value, name: str) -> tuple[int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name}: нужны ширина и высота")
    numbers = tuple(finite(item, name) for item in value)
    if any(not item.is_integer() or not 1 <= item <= 16384 for item in numbers):
        raise ValueError(f"{name}: размеры должны быть целыми от 1 до 16384")
    return int(numbers[0]), int(numbers[1])


@dataclass(frozen=True)
class HandSample:
    points: tuple[tuple[float, float, float], ...]
    handedness: str = ""
    handedness_score: float | None = None
    keypoint_scores: tuple[float, ...] = ()

    def landmarks(self):
        return SimpleNamespace(landmark=[SimpleNamespace(x=x, y=y, z=z) for x, y, z in self.points])

    def category(self):
        return SimpleNamespace(classification=[SimpleNamespace(
            # Existing selector requires a number; 1 is a neutral adapter value,
            # not a measured category probability. Record missing data as null.
            label=self.handedness, score=self.handedness_score if self.handedness_score is not None else 1.0,
        )])

    def as_dict(self) -> dict:
        return {"points": self.points, "handedness": self.handedness,
                "handedness_score": self.handedness_score,
                "keypoint_scores": self.keypoint_scores}

    @classmethod
    def from_dict(cls, value: dict) -> HandSample:
        raw = value["points"]
        if not isinstance(raw, list) or len(raw) != 21:
            raise ValueError("Для руки нужны ровно 21 точка")
        points = []
        for point in raw:
            if not isinstance(point, (list, tuple)) or len(point) not in (2, 3):
                raise ValueError("Точка должна содержать x, y и необязательную z")
            xyz = tuple(finite(item, "Координата") for item in point)
            points.append((*xyz[:2], xyz[2] if len(xyz) == 3 else 0.0))
        score = value.get("handedness_score")
        if score is not None:
            score = finite(score, "Сторона руки")
        if score is not None and not 0 <= score <= 1:
            raise ValueError("Оценка стороны руки должна быть от 0 до 1")
        keypoint_scores = tuple(finite(item, "Оценка точки") for item in value.get("keypoint_scores", ()))
        if keypoint_scores and (len(keypoint_scores) != 21 or any(not 0 <= item <= 1 for item in keypoint_scores)):
            raise ValueError("Оценки точек: нужны 21 число от 0 до 1")
        return cls(tuple(points), str(value.get("handedness", "")), score, keypoint_scores)


@dataclass
class Sample:
    timestamp: float
    width: int
    height: int
    hands: tuple[HandSample, ...] = ()
    image: np.ndarray | None = field(default=None, repr=False)
    inference_ms: float | None = None
    phase: str = ""
    target: tuple[float, float] | None = None
    expected_actions: tuple[str, ...] = ()
    clutch: bool = False

    def frame(self) -> np.ndarray:
        if self.image is not None:
            return self.image
        return np.zeros((self.height, self.width, 3), dtype=np.uint8)

    def as_dict(self) -> dict:
        return {"type": "frame", "timestamp": self.timestamp, "size": [self.width, self.height],
                "hands": [hand.as_dict() for hand in self.hands], "inference_ms": self.inference_ms,
                "phase": self.phase, "target": self.target, "expected_actions": self.expected_actions,
                "clutch": self.clutch}

    @classmethod
    def from_dict(cls, value: dict) -> Sample:
        if value.get("type") != "frame":
            raise ValueError("Ожидается запись кадра")
        timestamp = finite(value["timestamp"], "Время кадра")
        if timestamp < 0:
            raise ValueError("Время кадра не может быть отрицательным")
        width, height = dimensions(value["size"], "Кадр")
        inference = value.get("inference_ms")
        if inference is not None:
            inference = finite(inference, "Длительность модели")
            if inference < 0:
                raise ValueError("Длительность модели не может быть отрицательной")
        target = value.get("target")
        if target is not None:
            if not isinstance(target, (list, tuple)) or len(target) != 2:
                raise ValueError("Цель должна содержать x и y виртуального экрана")
            target = tuple(finite(item, "Цель") for item in target)
        actions = tuple(value.get("expected_actions", ()))
        if any(action not in ACTION_TYPES for action in actions):
            raise ValueError("Неизвестное ожидаемое действие мыши")
        hands = tuple(HandSample.from_dict(hand) for hand in value.get("hands", ()))
        if not isinstance(value.get("clutch", False), bool):
            raise ValueError("clutch: ожидается логическое значение")
        return cls(timestamp, width, height, hands, inference_ms=inference,
                   phase=str(value.get("phase", "")), target=target, expected_actions=actions,
                   clutch=value.get("clutch", False))


def demo_samples(count: int = 180, fps: float = 30.0) -> Iterable[Sample]:
    # Fabricated geometry, not a camera recording or a model accuracy dataset.
    base = [(0.50, 0.82), (0.44, 0.73), (0.39, 0.67), (0.34, 0.61), (0.29, 0.58),
            (0.44, 0.64), (0.43, 0.51), (0.43, 0.39), (0.42, 0.28),
            (0.53, 0.62), (0.54, 0.47), (0.55, 0.33), (0.56, 0.20),
            (0.61, 0.64), (0.63, 0.51), (0.65, 0.40), (0.67, 0.30),
            (0.68, 0.69), (0.71, 0.59), (0.73, 0.50), (0.75, 0.42)]
    for index in range(count):
        seconds = index / fps
        dx = 0.001 * math.sin(index * 1.7) if seconds < 2 else 0.10 * math.sin((seconds - 2) * 2)
        dy = 0.0 if seconds < 2 else 0.035 * math.cos((seconds - 2) * 1.3)
        points = tuple((x + dx, y + dy, 0.0) for x, y in base)
        hands = () if 4.5 <= seconds < 5.0 else (HandSample(points, "Right", 0.95),)
        yield Sample(1.0 + seconds, 640, 480, hands, phase="rest" if seconds < 2 else "movement")


class SnapshotLandmarker:
    """Feed an immutable model observation into the existing pipeline."""

    def __init__(self):
        self.packet = None

    def feed(self, sample: Sample):
        self.packet = LandmarkPacket(sample.timestamp, round(sample.timestamp * 1000), tuple(
            LandmarkedHand(hand.landmarks(), hand.category(),
                           hand.handedness_score if hand.handedness_score is not None else 1.0) for hand in sample.hands
        ))

    def submit(self, _frame, _timestamp):
        return -1

    def latest(self, after_timestamp=-1.0):
        return self.packet if self.packet is not None and self.packet.source_timestamp > after_timestamp else None

    def close(self):
        pass


class FakeMouse:
    def __init__(self):
        self.left_pressed = False
        self.moves = []

    def position(self):
        return 500, 400

    def move_to(self, x, y):
        self.moves.append((x, y))
        return True

    def left_down(self):
        self.left_pressed = True
        return True

    def left_up(self):
        self.left_pressed = False
        return True

    def click(self):
        return True

    def double_click(self):
        return True

    def scroll(self, _amount):
        return True

    def release_all(self):
        self.left_pressed = False

