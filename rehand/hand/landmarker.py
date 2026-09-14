from __future__ import annotations

import sys
import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

import cv2
import mediapipe as mp


@dataclass(frozen=True)
class LandmarkedHand:
    landmarks: object
    handedness: object
    confidence: float


@dataclass(frozen=True)
class LandmarkPacket:
    source_timestamp: float
    task_timestamp_ms: int
    hands: tuple[LandmarkedHand, ...]


def resource_path(relative: str) -> Path:
    root = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[2]))
    return root / relative


DEFAULT_HAND_MODEL = resource_path("assets/hand_landmarker.task")


class AsyncHandLandmarker:
    """Thread-safe latest-result adapter for MediaPipe Tasks LIVE_STREAM."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_HAND_MODEL,
        result_callback: Callable[[LandmarkPacket], None] | None = None,
        minimum_detection_confidence: float = 0.52,
        minimum_presence_confidence: float = 0.52,
        minimum_tracking_confidence: float = 0.50,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Не найдена модель руки: {self.model_path}")
        self._external_callback = result_callback
        self._lock = threading.RLock()
        self._latest: LandmarkPacket | None = None
        self._last_submit_ms = -1
        self._pending: dict[int, float] = {}
        self._pending_order: deque[int] = deque()
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=mp.tasks.vision.RunningMode.LIVE_STREAM,
            num_hands=1,
            min_hand_detection_confidence=minimum_detection_confidence,
            min_hand_presence_confidence=minimum_presence_confidence,
            min_tracking_confidence=minimum_tracking_confidence,
            result_callback=self._on_result,
        )
        self._landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)

    @property
    def available(self) -> bool:
        return self._landmarker is not None

    def submit(self, bgr_frame, source_timestamp: float) -> int:
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        with self._lock:
            task_timestamp_ms = max(
                self._last_submit_ms + 1,
                int(round(float(source_timestamp) * 1000.0)),
            )
            self._last_submit_ms = task_timestamp_ms
            self._pending[task_timestamp_ms] = float(source_timestamp)
            self._pending_order.append(task_timestamp_ms)
            # LIVE_STREAM may drop frames while the task is busy. Keeping a
            # short timestamp queue prevents dropped submissions accumulating.
            while len(self._pending_order) > 12:
                old = self._pending_order.popleft()
                self._pending.pop(old, None)
        self._landmarker.detect_async(image, task_timestamp_ms)
        return task_timestamp_ms

    @staticmethod
    def _landmark_list(points) -> object:
        return SimpleNamespace(landmark=list(points))

    @staticmethod
    def _handedness_list(categories) -> object:
        converted = [
            SimpleNamespace(
                score=float(getattr(category, "score", 1.0)),
                label=str(
                    getattr(category, "category_name", "")
                    or getattr(category, "display_name", "")
                ),
            )
            for category in categories
        ]
        return SimpleNamespace(classification=converted)

    def _on_result(self, result, _output_image, task_timestamp_ms: int) -> None:
        with self._lock:
            source_timestamp = self._pending.pop(
                int(task_timestamp_ms),
                float(task_timestamp_ms) / 1000.0,
            )
            while self._pending_order and self._pending_order[0] <= task_timestamp_ms:
                self._pending_order.popleft()
        hands: list[LandmarkedHand] = []
        hand_landmarks = tuple(getattr(result, "hand_landmarks", ()) or ())
        handedness = tuple(getattr(result, "handedness", ()) or ())
        for index, points in enumerate(hand_landmarks):
            categories = handedness[index] if index < len(handedness) else ()
            confidence = (
                float(getattr(categories[0], "score", 1.0)) if categories else 1.0
            )
            hands.append(
                LandmarkedHand(
                    self._landmark_list(points),
                    self._handedness_list(categories),
                    confidence,
                )
            )
        packet = LandmarkPacket(source_timestamp, int(task_timestamp_ms), tuple(hands))
        callback = None
        with self._lock:
            if self._latest is None or packet.source_timestamp >= self._latest.source_timestamp:
                self._latest = packet
                callback = self._external_callback
        if callback is not None:
            callback(packet)

    def latest(self, after_timestamp: float = -1.0) -> LandmarkPacket | None:
        with self._lock:
            if self._latest is None or self._latest.source_timestamp <= after_timestamp:
                return None
            return self._latest

    def close(self) -> None:
        with self._lock:
            landmarker, self._landmarker = self._landmarker, None
            self._pending.clear()
            self._pending_order.clear()
        if landmarker is not None:
            landmarker.close()


class LegacySynchronousHandLandmarker:
    """Compatibility adapter used only when Tasks or its model cannot start."""

    def __init__(self, model) -> None:
        self._model = model
        self._latest: LandmarkPacket | None = None

    def submit(self, bgr_frame, source_timestamp: float) -> int:
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        result = self._model.process(rgb)
        hands: list[LandmarkedHand] = []
        hand_landmarks = tuple(getattr(result, "multi_hand_landmarks", ()) or ())
        handedness = tuple(getattr(result, "multi_handedness", ()) or ())
        for index, landmarks in enumerate(hand_landmarks):
            handed = handedness[index] if index < len(handedness) else SimpleNamespace(classification=[])
            classifications = getattr(handed, "classification", ())
            confidence = float(getattr(classifications[0], "score", 1.0)) if classifications else 1.0
            hands.append(LandmarkedHand(landmarks, handed, confidence))
        timestamp_ms = int(round(float(source_timestamp) * 1000.0))
        self._latest = LandmarkPacket(float(source_timestamp), timestamp_ms, tuple(hands))
        return timestamp_ms

    def latest(self, after_timestamp: float = -1.0) -> LandmarkPacket | None:
        if self._latest is None or self._latest.source_timestamp <= after_timestamp:
            return None
        return self._latest

    def close(self) -> None:
        model, self._model = self._model, None
        if model is not None:
            model.close()
