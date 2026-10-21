from __future__ import annotations

from collections import deque
from typing import Deque, Optional

import cv2
import numpy as np


class FrameRateMeter:
    """Time-window FPS meter that ignores the unstable startup sample."""

    def __init__(
        self,
        window_seconds: float = 1.0,
        minimum_samples: int = 11,
        warmup_seconds: float = 0.5,
    ) -> None:
        self.window_seconds = max(0.1, float(window_seconds))
        self.minimum_samples = max(2, int(minimum_samples))
        self.warmup_seconds = max(0.0, float(warmup_seconds))
        self._timestamps: Deque[float] = deque()
        self._started_at: Optional[float] = None

    def reset(self, now: Optional[float] = None) -> None:
        self._timestamps.clear()
        self._started_at = now

    def tick(self, now: float) -> float:
        now = float(now)
        if self._started_at is None:
            self._started_at = now
        self._timestamps.append(now)
        cutoff = now - self.window_seconds
        # A slow stream still needs a reading: keep enough samples to warm up
        # even when collecting them takes longer than the nominal window.
        while len(self._timestamps) > self.minimum_samples and self._timestamps[0] < cutoff:
            self._timestamps.popleft()

        if now - self._started_at < self.warmup_seconds:
            return 0.0
        if len(self._timestamps) < self.minimum_samples:
            return 0.0
        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed <= 1e-6:
            return 0.0
        return (len(self._timestamps) - 1) / elapsed


class UniqueFrameRateMeter:
    """Measure source FPS without counting byte-identical repeated frames."""

    def __init__(self) -> None:
        self._meter = FrameRateMeter()
        self._fingerprint: np.ndarray | None = None
        self._latest_value = 0.0

    def reset(self, now: Optional[float] = None) -> None:
        self._meter.reset(now)
        self._fingerprint = None
        self._latest_value = 0.0

    @staticmethod
    def _sample(frame) -> np.ndarray:
        if frame.ndim == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame
        return cv2.resize(gray, (32, 18), interpolation=cv2.INTER_AREA)

    def tick(self, frame, now: float) -> float:
        sample = self._sample(frame)
        if self._fingerprint is not None and np.array_equal(sample, self._fingerprint):
            return self._latest_value
        self._fingerprint = sample.copy()
        measured = self._meter.tick(now)
        if measured > 0.0:
            self._latest_value = measured
        return self._latest_value
