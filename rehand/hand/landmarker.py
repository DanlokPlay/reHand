from __future__ import annotations

import math
import sys
import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

import cv2
import mediapipe as mp

from ..clock import monotonic
from .region import HandRegionTracker


@dataclass(frozen=True)
class LandmarkedHand:
    landmarks: object
    handedness: object
    confidence: float
    world_landmarks: object | None = None


@dataclass(frozen=True)
class LandmarkPacket:
    source_timestamp: float
    task_timestamp_ms: int
    hands: tuple[LandmarkedHand, ...]
    completed_at: float | None = None


def resource_path(relative: str) -> Path:
    root = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[2]))
    return root / relative


DEFAULT_HAND_MODEL = resource_path("assets/hand_landmarker.task")


class AsyncHandLandmarker:
    """One inference worker with one replaceable latest input frame."""

    allow_partial_palm = True
    require_measured_drag_release = True
    preserve_drag_on_finger_loss = True
    owns_frame_resize = True

    def __init__(
        self,
        model_path: str | Path = DEFAULT_HAND_MODEL,
        result_callback: Callable[[LandmarkPacket], None] | None = None,
        minimum_detection_confidence: float = 0.45,
        minimum_presence_confidence: float = 0.45,
        minimum_tracking_confidence: float = 0.42,
        static_image_mode: bool = False,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Не найдена модель руки: {self.model_path}")
        self._external_callback = result_callback
        self._static_image_mode = bool(static_image_mode)
        self._lock = threading.RLock()
        self._latest: LandmarkPacket | None = None
        self._last_submit_ms = -1
        self._pending: dict[int, float] = {}
        self._pending_order: deque[int] = deque()
        self._condition = threading.Condition(self._lock)
        self._queued = None
        self._input_generation = 0
        self.last_profile = {}
        self.addons = None
        self._last_input_at = -math.inf
        self._closing = False
        self._closed_event = threading.Event()
        self._error = None
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=mp.tasks.vision.RunningMode.IMAGE if self._static_image_mode else mp.tasks.vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=minimum_detection_confidence,
            min_hand_presence_confidence=minimum_presence_confidence,
            min_tracking_confidence=minimum_tracking_confidence,
        )
        self._landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)
        try:
            # VIDEO retains rectangles in its input coordinate system. Full
            # frame and cropped frame must never share that tracking memory.
            self._region_landmarker = (None if self._static_image_mode else
                mp.tasks.vision.HandLandmarker.create_from_options(options))
        except Exception:
            self._landmarker.close()
            raise
        self._worker = threading.Thread(target=self._run, name='hand-inference', daemon=True)
        self._worker.start()

    @property
    def available(self) -> bool:
        return not self._closing and self._landmarker is not None

    def submit(self, bgr_frame, source_timestamp: float) -> int:
        source_timestamp = float(source_timestamp)
        if not math.isfinite(source_timestamp):
            raise ValueError('Некорректное время кадра')
        with self._condition:
            if self._closing:
                return -1
            if self._error is not None:
                error, self._error = self._error, None
                raise RuntimeError(f'Ошибка распознавания: {error}') from error
            if source_timestamp <= self._last_input_at:
                return -1
            # The source owns its buffer; a queued frame must not change later.
            frame = bgr_frame.copy()
            task_timestamp_ms = max(
                self._last_submit_ms + 1,
                int(round(source_timestamp * 1000.0)),
            )
            self._last_submit_ms = task_timestamp_ms
            self._last_input_at = source_timestamp
            if self._queued is not None:
                replaced = self._queued[2]
                self._pending.pop(replaced, None)
                self._pending_order.remove(replaced)
            self._pending[task_timestamp_ms] = source_timestamp
            self._pending_order.append(task_timestamp_ms)
            self._queued = (frame, source_timestamp, task_timestamp_ms, self._input_generation)
            self._condition.notify()
        return task_timestamp_ms

    def _run(self):
        region_tracker, generation = HandRegionTracker(), None
        try:
            while True:
                with self._condition:
                    self._condition.wait_for(lambda: self._closing or self._queued is not None)
                    if self._closing:
                        return
                    frame, source_timestamp, stamp, frame_generation = self._queued
                    self._queued = None
                addons = self.addons
                addon_token = addons.token() if addons is not None else None
                try:
                    if generation != frame_generation:
                        region_tracker.reset()
                        generation = frame_generation
                    if addons is not None:
                        with self._lock:
                            reference = self._latest
                            same_size = self.last_profile.get('source_size') == (frame.shape[1],frame.shape[0])
                        if (same_size and reference is not None and reference.hands
                                and 0 <= source_timestamp-reference.source_timestamp <= .09):
                            # Only the box comes from the previous palm. Fingers
                            # are inferred on this frame in parallel with MP.
                            addons.queue_refinement(frame,reference.hands[0].landmarks,
                                source_timestamp,token=addon_token)
                    started = monotonic()
                    if self._static_image_mode:
                        region_tracker.reset()
                    working, region = region_tracker.prepare(frame, source_timestamp)
                    rgb = cv2.cvtColor(working, cv2.COLOR_BGR2RGB)
                    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    cropped = (region.left != 0 or region.top != 0
                               or region.width != frame.shape[1] or region.height != frame.shape[0])
                    backend = self._region_landmarker if cropped else self._landmarker
                    result = (backend.detect(image) if self._static_image_mode
                              else backend.detect_for_video(image, stamp))
                    result = region.restore(result)
                    region_tracker.observe(result, source_timestamp, frame.shape[1], frame.shape[0])
                    self.last_profile = dict(inference_ms=1000*(monotonic()-started),
                        input_size=(working.shape[1], working.shape[0]),
                        region=(region.left, region.top, region.width, region.height),
                        source_size=(frame.shape[1], frame.shape[0]))
                    with self._lock:
                        if self._closing or frame_generation != self._input_generation:
                            continue
                    if addons is not None:
                        addons.observe(frame,result.hand_landmarks[0] if result.hand_landmarks else None,source_timestamp,token=addon_token)
                    self._on_result(result, None, stamp)
                except Exception as error:
                    with self._condition:
                        self._error = error
                        self._pending.pop(stamp, None)
                        if stamp in self._pending_order:
                            self._pending_order.remove(stamp)
        finally:
            try:
                self._landmarker.close()
            finally:
                try:
                    if self._region_landmarker is not None and self._region_landmarker is not self._landmarker:
                        self._region_landmarker.close()
                finally:
                    self._region_landmarker = self._landmarker = None
                    self._closed_event.set()

    def invalidate(self):
        """Cancel pending input and make the worker reacquire in the full frame."""
        with self._condition:
            self._input_generation += 1
            self._queued = self._latest = None
            self._pending.clear()
            self._pending_order.clear()
        addons = getattr(self,'addons',None)
        if addons is not None:
            addons.invalidate()

    def configure_addons(self, rtmpose=False, flow=False):
        if self.addons is None and (rtmpose or flow):
            from .finger_addons import FingerAddons
            self.addons = FingerAddons()
        if self.addons is not None:
            self.addons.configure(rtmpose,flow)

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
            if getattr(self, '_closing', False):
                return
            source_timestamp = self._pending.get(int(task_timestamp_ms))
            if source_timestamp is None:
                return
            generation = getattr(self, '_input_generation', 0)
            while self._pending_order and self._pending_order[0] <= task_timestamp_ms:
                self._pending.pop(self._pending_order.popleft(), None)
        hands: list[LandmarkedHand] = []
        hand_landmarks = tuple(getattr(result, "hand_landmarks", ()) or ())
        handedness = tuple(getattr(result, "handedness", ()) or ())
        worlds = tuple(getattr(result, "hand_world_landmarks", ()) or ())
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
                    self._landmark_list(worlds[index]) if index < len(worlds) else None,
                )
            )
        packet = LandmarkPacket(source_timestamp, int(task_timestamp_ms), tuple(hands), monotonic())
        callback = None
        with self._lock:
            if (not getattr(self, '_closing', False)
                    and generation == getattr(self, '_input_generation', 0)
                    and (self._latest is None or packet.source_timestamp >= self._latest.source_timestamp)):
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
        with self._condition:
            self._closing = True
            self._queued = self._latest = None
            self._pending.clear()
            self._pending_order.clear()
            self._condition.notify_all()
        addons = getattr(self,'addons',None)
        if addons is not None:
            addons.close()

    def wait_closed(self, timeout=None):
        started = monotonic()
        if not self._closed_event.wait(timeout): return False
        addons = getattr(self,'addons',None)
        return addons is None or addons.wait_closed(None if timeout is None else max(0,timeout-(monotonic()-started)))
