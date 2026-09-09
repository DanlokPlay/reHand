from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


WINDOW_NAME = "reHand"
TARGET_WIDTH = 1280
TARGET_HEIGHT = 720
CAMERA_INDEX = 0
CAMERA_PROFILE_PATH = Path("camera_profile.json")
CAMERA_CANDIDATE_MODES = (
    (1280, 720),
    (960, 540),
    (640, 480),
)
CAMERA_TARGET_FPS = 30
CAMERA_MINIMUM_FPS = 24.0


@dataclass(frozen=True)
class HandTuning:
    fist_cooldown: float = 0.20
    single_click_cooldown: float = 0.30
    double_click_cooldown: float = 0.50
    double_click_window: float = 0.38
    pinch_release_delay: float = 0.06
    pinch_activate_ratio: float = 0.78
    pinch_release_ratio: float = 1.10
    pinch_close_scale: float = 0.48
    pinch_open_scale: float = 0.78
    pinch_min_close_distance: float = 0.045
    pinch_min_open_distance: float = 0.075
    pinch_z_alignment_max: float = 0.045
    click_confidence_activate: float = 0.68
    click_confidence_release: float = 0.42
    drag_confidence_activate: float = 0.78
    drag_confidence_release: float = 0.45
    gesture_recovery_delay: float = 0.22
    hand_memory_seconds: float = 0.45
    zone_hysteresis: float = 0.04
    physical_edge_margin: float = 0.03
    edge_recovery_seconds: float = 0.12
    motion_history_seconds: float = 0.18
    motion_history_size: int = 7
    gesture_history_seconds: float = 0.32
    click_confirmation_seconds: float = 0.07
    action_confirmation_seconds: float = 0.10
    minimum_detection_score: float = 0.52
    face_filter_interval: float = 0.50
    face_overlap_ratio: float = 0.88
    face_padding_x: float = 0.03
    face_padding_y: float = 0.06
    v_hold_seconds: float = 0.90
    v_release_seconds: float = 0.25
    v_progress_fall_seconds: float = 0.32
    scroll_speed: int = 5
    scroll_speed_minimum: int = 1
    scroll_speed_maximum: int = 20


@dataclass(frozen=True)
class CursorTuning:
    move_interval: float = 0.008
    deadzone_pixels: float = 2.5
    deadzone_max_pixels: float = 6.0
    smoothing_min_alpha: float = 0.55
    smoothing_max_alpha: float = 0.95
    fast_distance_pixels: float = 160.0
    relative_gain: float = 0.35
    relative_deadzone_pixels: float = 2.5
    relative_max_delta_palms: float = 0.85
    palm_scale_smoothing_seconds: float = 0.20
    palm_scale_reanchor_ratio: float = 0.25
    edge_overscan: float = 0.28
    edge_slowdown_margin: float = 0.12
    edge_slowdown_factor: float = 0.55
    click_precision_move_scale: float = 0.28


HAND_TUNING = HandTuning()
CURSOR_TUNING = CursorTuning()
