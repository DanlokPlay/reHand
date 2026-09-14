from __future__ import annotations

import os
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
    # The first mode is the predictable low-latency default. Remaining modes
    # are fallbacks and choices exposed by the camera panel.
    (1280, 720),
    (1920, 1080),
    (2560, 1440),
    (3840, 2160),
    (1600, 1200),
    (1280, 960),
    (1024, 768),
    (960, 540),
    (800, 600),
    (640, 480),
    (640, 360),
    (320, 240),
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
    pinch_drag_hold_seconds: float = 0.18
    pinch_visibility_grace: float = 0.25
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
    gesture_recovery_delay: float = 0.35
    hand_memory_seconds: float = 0.45
    zone_hysteresis: float = 0.04
    physical_edge_margin: float = 0.03
    gesture_safe_margin_x: float = 0.12
    gesture_safe_margin_y: float = 0.15
    gesture_partial_tolerance: float = 0.12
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
    v_hold_seconds: float = 0.40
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
    click_precision_move_scale: float = 0.42
    drag_move_scale: float = 0.72
    motion_scale_slow_seconds: float = 0.06
    motion_scale_restore_seconds: float = 0.14
    absolute_margin_minimum: float = 0.05
    absolute_margin_minimum_x: float = 0.12
    absolute_margin_minimum_y: float = 0.15
    absolute_margin_maximum: float = 0.24
    absolute_margin_safety: float = 0.04
    absolute_margin_smoothing_seconds: float = 0.35
    one_euro_min_cutoff: float = 1.25
    one_euro_beta: float = 0.012
    one_euro_derivative_cutoff: float = 1.0


@dataclass(frozen=True)
class TrackingTuning:
    tracked_landmark_age: float = 0.055
    predicted_landmark_age: float = 0.120
    lost_after: float = 0.250
    acquisition_detections: int = 2
    acquisition_max_gap: float = 0.180
    fusion_correction_seconds: float = 0.080
    fusion_max_correction_palms: float = 0.25
    history_seconds: float = 0.40
    flow_minimum_points: int = 6
    flow_target_points: int = 24
    flow_minimum_inlier_ratio: float = 0.50
    flow_max_fb_error_pixels: float = 1.50
    flow_max_fb_error_palm_ratio: float = 0.01
    working_max_width: int = 1280


HAND_TUNING = HandTuning()
CURSOR_TUNING = CursorTuning()
TRACKING_TUNING = TrackingTuning()
