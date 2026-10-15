"""Compare temporal landmarks with an independent measurement on demand.

No camera, MediaPipe or OS input is owned here. Coordinates are normalized;
quality checks use camera pixels and palm size, independently of screen gain.
The returned raw skeleton is never a blend of incompatible measurements.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from types import SimpleNamespace
from typing import Callable

import numpy as np

from rehand.config import TRACKING_TUNING
from rehand.hand.controller import HandController, PinchState
from rehand.hand.gesture_engine import GestureEngine
from rehand.hand.gestures import GestureObservation

PALM = (0, 5, 9, 13, 17)
TIPS = (4, 8)


def valid_points(value):
    if value is None:
        return None
    array = np.asarray(value, dtype=float)
    if array.shape != (21, 3) or not np.isfinite(array).all():
        return None
    return array.copy()


def as_landmarks(points):
    return SimpleNamespace(landmark=[SimpleNamespace(x=x, y=y, z=z) for x, y, z in points])


def pixel_points(points, size):
    return points[:, :2] * np.asarray(size)


def palm_size(points):
    return max(8.0, float(np.linalg.norm(points[0] - points[9])),
               float(np.linalg.norm(points[5] - points[17])))


def aligned_reference(previous, current):
    """Fit translation, rotation and scale using only the five palm supports."""
    a, b = previous[list(PALM)], current[list(PALM)]
    ca, cb = a.mean(axis=0), b.mean(axis=0)
    x, y = a - ca, b - cb
    u, singular, vt = np.linalg.svd(x.T @ y)
    sign = np.ones(2)
    if np.linalg.det(u @ vt) < 0:
        sign[-1] = -1
    rotation = (u * sign) @ vt
    scale = float(np.sum(singular * sign) / max(1e-8, np.sum(x * x)))
    fitted = (previous - ca) @ rotation * scale + cb
    return fitted, scale


@dataclass(frozen=True)
class Residual:
    palm: float
    tips: float
    scale: float


def residual(previous, current):
    fitted, scale = aligned_reference(previous, current)
    errors = np.linalg.norm(current - fitted, axis=1)
    return Residual(float(np.sqrt(np.mean(errors[list(PALM)] ** 2))),
                    float(np.max(errors[list(TIPS)])), scale)


@dataclass(frozen=True)
class Tuning:
    palm_residual_fraction: float = .12
    tip_residual_fraction: float = .22
    agreement_fraction: float = .14
    minimum_jump_pixels: float = 4.0
    check_interval: float = .25
    maximum_reference_gap: float = .18


@dataclass(frozen=True)
class Decision:
    points: object
    palm_valid: bool
    fingers_valid: bool
    checked: bool = False
    reason: str = "video"
    palm_residual: float = 0.0
    tip_residual: float = 0.0


class SelectiveRecovery:
    def __init__(self, tuning=Tuning()):
        self.tuning = tuning
        self.reference = None
        self.reference_at = None
        self.last_at = -math.inf
        self.last_check_at = -math.inf

    def reset(self):
        self.reference = None
        self.reference_at = None
        self.last_at = self.last_check_at = -math.inf

    def _remember(self, points, now):
        self.reference = points.copy()
        self.reference_at = now

    def update(self, raw, now: float, size, redetect: Callable, *, completed_at=None):
        now = float(now)
        if not math.isfinite(now) or now <= self.last_at:
            return Decision(None, False, False, reason="old")
        source_gap = now - self.last_at
        self.last_at = now
        if completed_at is not None and not 0 <= completed_at - now <= TRACKING_TUNING.tracked_landmark_age:
            return Decision(None, False, False, reason="stale")
        points = valid_points(raw)
        checked = False
        if points is None:
            if now - self.last_check_at >= self.tuning.check_interval - 1e-9:
                checked = True
                self.last_check_at = now
                points = valid_points(redetect())
            if points is None:
                self.reference = self.reference_at = None
                return Decision(None, False, False, checked, "missing")
            self._remember(points, now)
            return Decision(points, True, True, checked, "reacquired")
        if self.reference is None or source_gap > self.tuning.maximum_reference_gap:
            # Reacquisition is explicit; gesture rearming belongs to the action gate.
            self._remember(points, now)
            return Decision(points, True, True, reason="acquired")
        previous = pixel_points(self.reference, size)
        current = pixel_points(points, size)
        measurement = residual(previous, current)
        scale = palm_size(current)
        palm_limit = max(self.tuning.minimum_jump_pixels, self.tuning.palm_residual_fraction * scale)
        tip_limit = max(self.tuning.minimum_jump_pixels, self.tuning.tip_residual_fraction * scale)
        palm_bad = measurement.palm > palm_limit or not .625 <= measurement.scale <= 1.6
        fingers_bad = palm_bad or measurement.tips > tip_limit
        if not fingers_bad:
            self._remember(points, now)
            return Decision(points, True, True, palm_residual=measurement.palm, tip_residual=measurement.tips)
        reason = "limited"
        palm_valid, fingers_valid = not palm_bad, False
        if now - self.last_check_at >= self.tuning.check_interval - 1e-9:
            checked = True
            self.last_check_at = now
            independent = valid_points(redetect())
            reason = "unconfirmed"
            if independent is not None:
                fresh = pixel_points(independent, size)
                fresh_scale = palm_size(fresh)
                agreement = max(self.tuning.minimum_jump_pixels, self.tuning.agreement_fraction * fresh_scale)
                palm_agrees = float(np.max(np.linalg.norm(current[list(PALM)] - fresh[list(PALM)], axis=1))) <= agreement
                tips_agree = float(np.max(np.linalg.norm(current[list(TIPS)] - fresh[list(TIPS)], axis=1))) <= agreement
                fresh_residual = residual(previous, fresh)
                fresh_fits = (fresh_residual.palm <= palm_limit and fresh_residual.tips <= tip_limit
                              and .625 <= fresh_residual.scale <= 1.6)
                if palm_agrees and tips_agree:
                    # Two independent measurements support even a fast new pose.
                    palm_valid = fingers_valid = True
                    reason = "confirmed_motion"
                elif fresh_fits and fresh_residual.tips < measurement.tips * .7:
                    points = independent
                    palm_valid = fingers_valid = True
                    reason = "image_correction"
                else:
                    palm_valid = palm_valid and palm_agrees
        if palm_valid and fingers_valid:
            self._remember(points, now)
        return Decision(points, palm_valid, fingers_valid, checked, reason, measurement.palm, measurement.tips)

class GuardedActions:
    """Feed confirmed observations to the original controller, never to Windows."""
    uncertainty_grace = .12

    def __init__(self):
        self.controller = HandController()
        self.engine = GestureEngine()
        self.last_at = -math.inf
        self.uncertain_since = None
        self.rearm_required = False
        self.open_samples = 0

    def cancel(self, now):
        commands = self.controller.set_hand_missing(now)
        self.engine.reset()
        self.uncertain_since = None
        self.rearm_required = True
        self.open_samples = 0
        return commands

    def update(self, measured: GestureObservation | None, now, *, present=True, reliable=True, completed_at=None):
        if not math.isfinite(now) or now <= self.last_at:
            return []
        gap = now - self.last_at
        self.last_at = now
        if (not present or measured is None and reliable
                or completed_at is not None and not 0 <= completed_at - now <= TRACKING_TUNING.tracked_landmark_age
                or math.isfinite(gap) and gap > TRACKING_TUNING.acquisition_max_gap):
            return self.cancel(now)
        if not reliable:
            self.open_samples = 0
            if self.uncertain_since is None:
                self.uncertain_since = now
            if now - self.uncertain_since >= self.uncertainty_grace - 1e-9:
                # Retain the timeout marker: repeated bad frames cannot rearm.
                started = self.uncertain_since
                commands = self.cancel(now)
                self.uncertain_since = started
                return commands
            return []
        if self.uncertain_since is not None:
            paused = now - self.uncertain_since
            if self.controller.pinch_state == PinchState.PENDING:
                self.controller.pinch_started_at += paused
            if self.controller.pinch_state == PinchState.RELEASING:
                self.controller.pinch_release_started_at += paused
            self.controller.last_update_at = now
            self.uncertain_since = None
        if self.rearm_required:
            opened = measured.pinch_available and measured.pinch_released and not measured.pinch_pressed
            self.open_samples = self.open_samples + 1 if opened else 0
            if self.open_samples < 2:
                return []
            self.rearm_required = False
            self.open_samples = 0
            self.engine.reset()
        observation = self.engine.update(measured, now)
        return self.controller.update(observation, now=now, pinch_available=observation.pinch_available)
