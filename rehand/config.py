from __future__ import annotations

import os
import math
from dataclasses import dataclass
from pathlib import Path


WINDOW_NAME = "reHand"
TARGET_WIDTH = 1280
TARGET_HEIGHT = 720
CAMERA_INDEX = 0
CAMERA_PROFILE_PATH = (
    Path(os.environ.get("LOCALAPPDATA", Path.home()))
    / "reHand"
    / "camera_profile.json"
)
CAMERA_CANDIDATE_MODES = (
    # Try common low-latency modes first. The UI never presents an untested
    # candidate as if the camera had advertised support for it.
    (1280, 720),
    (960, 540),
    (640, 480),
    (640, 360),
    (1920, 1080),
)
CAMERA_TARGET_FPS = 30
CAMERA_MINIMUM_FPS = 24.0


@dataclass(frozen=True)
class HandTuning:
    pinch_release_delay: float = 0.06
    pinch_drag_hold_seconds: float = 0.30
    pinch_visibility_grace: float = 0.25
    pinch_occlusion_grace: float = 0.60
    pinch_activate_ratio: float = 0.78
    pinch_release_ratio: float = 0.90
    pinch_close_scale: float = 0.48
    pinch_open_scale: float = 0.78
    pinch_min_close_distance: float = 0.045
    pinch_min_open_distance: float = 0.075
    pinch_z_alignment_max: float = 0.080
    physical_edge_margin: float = 0.02
    gesture_partial_tolerance: float = 0.30
    motion_history_seconds: float = 0.18
    motion_history_size: int = 7
    v_hold_seconds: float = 0.40
    v_release_seconds: float = 0.25
    v_progress_fall_seconds: float = 0.32
    scroll_speed: int = 5
    scroll_speed_minimum: int = 1
    scroll_speed_maximum: int = 20


@dataclass(frozen=True)
class CursorTuning:
    deadzone_pixels: float = 11.0
    deadzone_max_pixels: float = 15.0
    smoothing_min_alpha: float = 0.27
    smoothing_max_alpha: float = 0.92
    fast_distance_pixels: float = 35.0
    cursor_settle_delay_seconds: float = 0.075
    cursor_settle_ramp_seconds: float = 0.12
    palm_scale_smoothing_seconds: float = 0.20
    palm_scale_reanchor_ratio: float = 0.25
    absolute_control_left: float = 0.26
    absolute_control_right: float = 0.77
    absolute_control_top: float = 0.58
    absolute_control_bottom: float = 0.86


@dataclass(frozen=True)
class TrackingTuning:
    tracked_landmark_age: float = 0.090
    predicted_landmark_age: float = 0.180
    lost_after: float = 0.320
    acquisition_detections: int = 2
    acquisition_max_gap: float = 0.180
    working_max_width: int = 640
    visual_landmark_age: float = 0.250


HAND_TUNING = HandTuning()
CURSOR_TUNING = CursorTuning()
TRACKING_TUNING = TrackingTuning()


@dataclass(frozen=True)
class ControlArea:
    left: float
    right: float
    top: float
    bottom: float


COMPACT_CONTROL_AREA = ControlArea(
    CURSOR_TUNING.absolute_control_left, CURSOR_TUNING.absolute_control_right,
    CURSOR_TUNING.absolute_control_top, CURSOR_TUNING.absolute_control_bottom,
)
EXPANDED_CONTROL_AREA = ControlArea(0.20, 0.83, 0.48, 0.86)


def validated_control_area(values) -> ControlArea | None:
    if not isinstance(values, (tuple, list)) or len(values) != 4:
        return None
    if any(type(value) not in (int, float) or not 0 <= value <= 1 or not math.isfinite(value) for value in values):
        return None
    left, right, top, bottom = map(float, values)
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1
            and right-left >= .1-1e-9 and bottom-top >= .1-1e-9):
        return None
    return ControlArea(left, right, top, bottom)


def control_area_for(name: str, custom_area=None) -> ControlArea:
    if name == 'custom':
        return validated_control_area(custom_area) or COMPACT_CONTROL_AREA
    return EXPANDED_CONTROL_AREA if name == 'expanded' else COMPACT_CONTROL_AREA


def area_margins(area: ControlArea, mirror: bool) -> tuple[float, float, float, float]:
    left, right = (1-area.right, area.left) if mirror else (area.left, 1-area.right)
    return tuple(round(value*100, 6) for value in (left, right, area.top, 1-area.bottom))


def area_from_margins(left: float, right: float, top: float, bottom: float, *, mirror: bool) -> ControlArea | None:
    if any(not math.isfinite(value) or not 0 <= value <= 90 for value in (left,right,top,bottom)):
        return None
    if mirror:
        left, right = right, left
    return validated_control_area((left/100, 1-right/100, top/100, 1-bottom/100))
