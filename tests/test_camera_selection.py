import json

import cv2
import numpy as np

from rehand.camera import (
    CameraDevice,
    CameraFormat,
    CameraProfile,
    CameraService,
    load_saved_camera_profile,
    ordered_camera_devices,
    resolution_options,
    resolution_order_for_device,
    verified_resolution_options,
)
from rehand.camera.capture import CameraProbe
from rehand.config import CAMERA_TARGET_FPS


def device(device_id: str, index: int = 0) -> CameraDevice:
    return CameraDevice(device_id, index, cv2.CAP_MSMF, device_id)


def profile(device_id: str, width: int = 1920, height: int = 1080) -> CameraProfile:
    return CameraProfile(
        device_index=0,
        backend=cv2.CAP_MSMF,
        fourcc="MJPG",
        width=width,
        height=height,
        requested_fps=30,
        measured_fps=30.0,
        device_id=device_id,
        device_name=device_id,
    )


def test_default_camera_mode_is_720p30():
    assert CAMERA_TARGET_FPS == 30
    options = resolution_options(device("camera-a"))
    assert (options[0].width, options[0].height, options[0].fps) == (1280, 720, 30)


def test_saved_camera_and_resolution_are_attempted_first():
    first = device("camera-a")
    saved = device("camera-b", 1)
    saved_profile = profile(saved.id, 1920, 1080)

    ordered = ordered_camera_devices((first, saved), saved_profile)
    resolutions = resolution_order_for_device(saved, saved_profile)

    assert ordered == (saved, first)
    assert resolutions[:2] == ((1920, 1080), (1280, 720))


def test_explicit_camera_choice_has_priority_over_saved_camera():
    explicit = device("camera-a")
    saved = device("camera-b", 1)

    assert ordered_camera_devices((explicit, saved), profile(saved.id), explicit.id) == (
        explicit,
        saved,
    )


def test_automatic_selection_prefers_physical_webcam_over_saved_virtual_camera():
    physical = device('webcam', 1)
    virtual = device('virtual:obs')
    assert ordered_camera_devices((virtual, physical), profile(virtual.id)) == (physical, virtual)
    assert ordered_camera_devices((physical, virtual), profile(physical.id), virtual.id) == (virtual, physical)


def test_source_manager_migrates_unambiguous_legacy_id_and_rejects_missing_choice(monkeypatch, tmp_path):
    import pytest
    from rehand.sources import SourceManager
    from rehand.settings import Settings
    from rehand.camera.history import ModeHistory
    from dataclasses import replace
    monkeypatch.setattr('rehand.sources.load_saved_camera_profile', lambda: None)
    manager = SourceManager(ModeHistory(tmp_path/'modes.json'))
    first = device('usb:1234:5678:camera@one')
    second = device('usb:1234:5678:camera@two', 1)
    manager.devices = (first,)
    settings = Settings(camera_id=first.legacy_id)
    assert manager.candidates(settings)[0].device_id == first.id
    manager.devices = (first, second)
    with pytest.raises(RuntimeError):
        manager.candidates(settings)
    assert manager.candidates(replace(settings, camera_id=second.id))[0].device_id == second.id
    with pytest.raises(RuntimeError):
        manager.candidates(replace(settings, camera_id='missing'))


def test_declared_resolution_is_added_once():
    camera = CameraDevice(
        "camera-a",
        0,
        cv2.CAP_MSMF,
        "Camera A",
        formats=(CameraFormat(1920, 1080, 30), CameraFormat(1280, 720, 60)),
    )

    options = resolution_options(camera)
    pairs = [(item.width, item.height) for item in options]

    assert pairs[0] == (1280, 720)
    assert pairs.count((1280, 720)) == 1
    assert pairs.count((1920, 1080)) == 1


def test_only_verified_resolutions_are_sorted_for_picker():
    options = verified_resolution_options([
        CameraFormat(1920, 1080, 15),
        CameraFormat(640, 480, 30),
        CameraFormat(1920, 1080, 30),
        CameraFormat(1280, 720, 30),
    ])
    assert [(item.width, item.height) for item in options] == [
        (640, 480), (1280, 720), (1920, 1080),
    ]
    assert options[-1].fps == 30




def test_saved_profile_loads_independently_of_current_camera(tmp_path):
    path = tmp_path / "camera.json"
    path.write_text(json.dumps(profile("camera-b").__dict__), encoding="utf-8")

    assert load_saved_camera_profile(path).device_id == "camera-b"


class FakeCapture:
    def release(self):
        return None


def test_strict_manual_resolution_rejects_driver_fallback(monkeypatch, tmp_path):
    service = CameraService(
        device_index=0,
        profile_path=tmp_path / "profile.json",
        candidate_modes=((1920, 1080),),
        strict_resolution=True,
        use_saved_profile=False,
    )
    monkeypatch.setattr(service, "_open_capture", lambda _backend: FakeCapture())
    monkeypatch.setattr(
        service,
        "_apply_mode",
        lambda *_args, **_kwargs: CameraProbe(
            width=640,
            height=480,
            measured_fps=30.0,
            read_success_ratio=1.0,
        ),
    )

    status = service.open()

    assert not status.ready
    assert "1920×1080" in status.error
    assert not service.profile_path.exists()
