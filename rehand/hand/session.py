from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from ..config import TRACKING_TUNING, TrackingTuning


class TrackingState(str, Enum):
    TRACKED = "TRACKED"
    PREDICTED = "PREDICTED"
    HOLD = "HOLD"
    LOST = "LOST"


@dataclass(frozen=True)
class SessionUpdate:
    state: TrackingState
    session_id: int
    started: bool = False
    became_lost: bool = False

    @property
    def cursor_allowed(self) -> bool:
        return self.state in (TrackingState.TRACKED, TrackingState.PREDICTED)

    @property
    def new_gestures_allowed(self) -> bool:
        return self.state == TrackingState.TRACKED


class HandSession:
    def __init__(self, tuning: TrackingTuning = TRACKING_TUNING) -> None:
        self.tuning = tuning
        self.state = TrackingState.LOST
        self.session_id = 0
        self.last_landmark_at: float | None = None
        self.last_usable_at: float | None = None
        self._just_started = False

    def reset(self) -> None:
        self.state = TrackingState.LOST
        self.last_landmark_at = None
        self.last_usable_at = None
        self._just_started = False

    def observe_landmark(self, timestamp: float, palm_safe: bool = True) -> SessionUpdate:
        timestamp = float(timestamp)
        if not palm_safe:
            return SessionUpdate(self.state, self.session_id)
        started = self.state == TrackingState.LOST
        if started:
            self.session_id += 1
            self._just_started = True
        self.last_landmark_at = timestamp
        self.last_usable_at = timestamp
        self.state = TrackingState.TRACKED
        return SessionUpdate(self.state, self.session_id, started=started)

    def update(
        self,
        now: float,
        flow_valid: bool,
        palm_safe: bool = True,
    ) -> SessionUpdate:
        now = float(now)
        if self.last_usable_at is None:
            self.state = TrackingState.LOST
            return SessionUpdate(self.state, self.session_id)

        landmark_age = (
            float("inf")
            if self.last_landmark_at is None
            else max(0.0, now - self.last_landmark_at)
        )
        previous = self.state
        if landmark_age > self.tuning.lost_after:
            self.state = TrackingState.LOST
            self.last_landmark_at = None
            self.last_usable_at = None
            self._just_started = False
            return SessionUpdate(
                self.state,
                self.session_id,
                became_lost=previous != TrackingState.LOST,
            )

        if not palm_safe or not flow_valid:
            self.state = TrackingState.HOLD
        elif landmark_age <= self.tuning.tracked_landmark_age:
            self.state = TrackingState.TRACKED
        elif landmark_age <= self.tuning.predicted_landmark_age:
            self.state = TrackingState.PREDICTED
        else:
            self.state = TrackingState.HOLD

        self._just_started = False
        return SessionUpdate(self.state, self.session_id)
