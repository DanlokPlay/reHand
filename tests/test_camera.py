import cv2
import json

from rehand.camera import (
    CameraCandidate,
    CameraService,
    camera_backend_order,
    camera_fourcc_order,
    choose_best_resolution,
    choose_camera_candidate,
)


def test_exact_resolution_wins_in_priority_order():
    attempts = [
        (3840, 2160, 640, 480),
        (1920, 1080, 1920, 1080),
        (1280, 720, 1280, 720),
    ]
    assert choose_best_resolution(attempts) == (1920, 1080)


def test_largest_actual_resolution_is_fallback():
    attempts = [
        (3840, 2160, 640, 480),
        (1920, 1080, 1280, 720),
        (1280, 720, 1024, 768),
    ]
    assert choose_best_resolution(attempts) == (1280, 720)


def test_first_camera_candidate_with_reliable_fps_wins():
    slow_directshow = CameraCandidate(cv2.CAP_DSHOW, "MJPG", 1280, 720, 30, 7.7)
    fast_msmf = CameraCandidate(cv2.CAP_MSMF, "MJPG", 1280, 720, 30, 30.2)
    assert choose_camera_candidate([slow_directshow, fast_msmf]) == fast_msmf


def test_fastest_camera_candidate_is_used_when_all_are_slow():
    first = CameraCandidate(cv2.CAP_MSMF, "MJPG", 1280, 720, 30, 12.0)
    second = CameraCandidate(cv2.CAP_DSHOW, "MJPG", 640, 480, 30, 18.0)
    assert choose_camera_candidate([first, second]) == second


def test_media_foundation_is_the_default_backend():
    assert camera_backend_order()[0] == cv2.CAP_MSMF


def test_virtual_camera_uses_native_format_before_forced_fourcc():
    assert camera_fourcc_order(is_virtual=True) == ("", "YUY2", "MJPG")


def test_physical_camera_keeps_mjpg_fast_path():
    assert camera_fourcc_order(is_virtual=False) == ("MJPG", "", "YUY2")


def test_legacy_camera_profile_is_reprobed(tmp_path):
    profile_path = tmp_path / "camera_profile.json"
    profile_path.write_text(
        json.dumps(
            {
                "device_index": 0,
                "backend": cv2.CAP_DSHOW,
                "fourcc": "MJPG",
                "width": 1280,
                "height": 720,
            }
        ),
        encoding="utf-8",
    )
    assert CameraService(profile_path=profile_path)._load_profile() is None
