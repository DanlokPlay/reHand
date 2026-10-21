"""Turn fresh landmark measurements into stable, mutually exclusive gestures.

This module never sees predicted landmarks or mouse state. The controller owns
click/drag timing; this layer owns only recognition across camera samples.
"""

from __future__ import annotations

from ..clock import monotonic

from .gestures import GestureObservation


class _HoldSignal:
    def __init__(self, activation_seconds: float, release_seconds: float) -> None:
        self.activation_seconds = activation_seconds
        self.release_seconds = release_seconds
        self.reset()

    def reset(self) -> None:
        self.active = False
        self.started_at: float | None = None
        self.ended_at: float | None = None

    def update(self, measured: bool, now: float) -> bool:
        if measured:
            if self.started_at is None:
                self.started_at = now
            self.ended_at = None
            if now - self.started_at >= self.activation_seconds:
                self.active = True
        else:
            self.started_at = None
            if self.active:
                if self.ended_at is None:
                    self.ended_at = now
                if now - self.ended_at >= self.release_seconds:
                    self.reset()
        return self.active


class _PinchSignal:
    """A measured opening prepares the next pinch without a timing gate."""

    READY_WINDOW = 0.20
    SAMPLE_GAP = 0.18
    AMBIGUOUS_RELEASE = 0.12

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.active = False
        self.ready_until = float("-inf")
        self.candidate_at: float | None = None
        self.ambiguous_since: float | None = None
        self.prepared = False
        self.last_sample_at: float | None = None

    def update(self, measured: GestureObservation, now: float) -> bool:
        if (not measured.pinch_available or (self.last_sample_at is not None
                and now-self.last_sample_at > self.SAMPLE_GAP)):
            self.prepared = False
            self.ready_until = float("-inf")
            self.candidate_at = None
        self.last_sample_at = now
        if measured.pinch_available and measured.pinch_ready:
            self.ready_until = now + self.READY_WINDOW

        if self.active:
            if measured.pinch_pressed:
                self.ambiguous_since = None
            elif measured.pinch_released:
                self.active = False
                self.ambiguous_since = None
                self.prepared = measured.pinch_available
            else:
                if self.ambiguous_since is None:
                    self.ambiguous_since = now
                elif now - self.ambiguous_since >= self.AMBIGUOUS_RELEASE:
                    self.active = False
                    self.ambiguous_since = None
                    self.prepared = False
                    self.ready_until = float("-inf")
            return self.active

        if not measured.pinch_pressed:
            self.candidate_at = None
            if measured.pinch_available and measured.pinch_released:
                self.prepared = True
            return False

        if (
            measured.pinch_deep
            or self.prepared
            or now <= self.ready_until
            or (
                self.candidate_at is not None
                and now - self.candidate_at <= self.SAMPLE_GAP
            )
        ):
            self.active = True
            self.candidate_at = None
            self.prepared = False
            return True

        self.candidate_at = now
        return False


class _ScrollSignal:
    def __init__(self):
        self.reset()

    def reset(self):
        self.active = self.candidate = None
        self.started_at = self.last_measured = None
        self.samples = 0

    def update(self, direction, now, *, neutral=False):
        if neutral or (self.last_measured is not None and now - self.last_measured > 0.18):
            self.reset()
        if direction is None:
            self.candidate, self.started_at, self.samples = None, None, 0
            if self.last_measured is not None and now - self.last_measured > 0.12:
                self.active = None
            return self.active, False
        self.last_measured = now
        if direction == self.active:
            return self.active, True
        self.active = None
        if direction != self.candidate:
            self.candidate, self.started_at, self.samples = direction, now, 0
        self.samples += 1
        if self.samples >= 2 and now - self.started_at >= 0.12 - 1e-9:
            self.active, self.candidate = direction, None
        return self.active, self.active == direction


class GestureEngine:
    """Confirm each gesture once and give pinch priority over other actions."""

    def __init__(self) -> None:
        self.pinch = _PinchSignal()
        self.v_sign = _HoldSignal(0.0, 0.08)
        self.scroll = _ScrollSignal()

    def reset(self) -> None:
        self.pinch.reset()
        self.v_sign.reset()
        self.scroll.reset()

    def update(
        self, measured: GestureObservation, now: float | None = None
    ) -> GestureObservation:
        now = monotonic() if now is None else now
        pinch_pressed = self.pinch.update(measured, now)
        # A pinch can briefly resemble V or a fist during finger motion. Its
        # action must finish before a different gesture can take control.
        suppress_other = pinch_pressed or measured.pinch_pressed
        v_sign = self.v_sign.update(measured.v_sign and not suppress_other, now)
        if suppress_other or v_sign:
            self.scroll.reset()
        direction, supported = self.scroll.update(
            None if suppress_other or v_sign else measured.scroll_direction,
            now, neutral=measured.scroll_neutral,
        )
        return GestureObservation(
            fist=measured.fist,
            pinch_ready=measured.pinch_ready,
            pinch_pressed=pinch_pressed,
            pinch_deep=measured.pinch_deep and pinch_pressed,
            # Expiring an uncertain signal cancels a tap; only measured
            # separation may authorize the click at the end of that tap.
            pinch_released=measured.pinch_released and not pinch_pressed,
            middle_pinch=measured.middle_pinch,
            scroll_direction=direction,
            v_sign=v_sign and not suppress_other,
            scroll_measured=supported,
            scroll_neutral=measured.scroll_neutral,
            pinch_available=measured.pinch_available,
            # Confirmation may bridge an uncertain opening. Only the current
            # measured contact may count toward starting a drag.
            pinch_contact=(measured.pinch_pressed if measured.pinch_contact is None
                           else measured.pinch_contact),
            scroll_reason=measured.scroll_reason,
        )
