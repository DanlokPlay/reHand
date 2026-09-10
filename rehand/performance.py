from __future__ import annotations

from collections import deque
from typing import Deque, Optional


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
        while len(self._timestamps) > 1 and self._timestamps[0] < cutoff:
            self._timestamps.popleft()

        if now - self._started_at < self.warmup_seconds:
            return 0.0
        if len(self._timestamps) < self.minimum_samples:
            return 0.0
        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed <= 1e-6:
            return 0.0
        return (len(self._timestamps) - 1) / elapsed
