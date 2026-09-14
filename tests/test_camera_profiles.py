import cv2

from rehand.camera import CameraCandidate, choose_best_camera_candidate, rank_camera_candidates


def candidate(width, height, requested, measured, success=1.0, age=0.0):
    return CameraCandidate(
        cv2.CAP_MSMF,
        "MJPG",
        width,
        height,
        requested,
        measured,
        read_success_ratio=success,
        frame_age_p95_ms=age,
    )


def test_stable_720p60_beats_4k30_for_control():
    high_resolution = candidate(3840, 2160, 30, 30.0)
    fast = candidate(1280, 720, 60, 59.5)

    assert choose_best_camera_candidate([high_resolution, fast]) == fast


def test_720p60_beats_1080p60_when_equally_stable_for_lower_latency():
    low = candidate(1280, 720, 60, 59.0)
    high = candidate(1920, 1080, 60, 59.0)

    assert choose_best_camera_candidate([low, high]) == low


def test_unstable_high_mode_loses_to_stable_profile():
    unstable = candidate(1920, 1080, 60, 60.0, success=0.80)
    stable = candidate(1280, 720, 30, 29.0)

    assert rank_camera_candidates([unstable, stable])[0] == stable
