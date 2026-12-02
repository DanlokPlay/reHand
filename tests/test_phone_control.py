import ctypes
import subprocess
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from rehand.camera.android import wait_for_device
from rehand.camera.phone_modes import camera_capabilities, phone_modes, broken_green_frame
from rehand.hand.gestures import observe_gestures
from rehand.settings import Settings, SettingsStore
from rehand.windows_timing import InputTiming, PowerState
from .test_double_pinch import tap_hand
from .test_pinch_pointer import apply, system
from .test_scrcpy import LISTING, configured
from .test_native_ui import qt, preview_service
from rehand.ui.main_window import MainWindow
from rehand.ui.camera_page import CameraPage
from rehand.camera.scrcpy import ScrcpyCameraService, _Attempt
from rehand.camera.phone_video import DecodedVideo


POCO = '''--camera-id=0 (back, 4624x3472, fps={10, 15, 30})
 - 4624x3472
 - 1920x1080
 - 1280x720
 High speed capture (--camera-high-speed):
 - 1280x720 (fps={120, 240})
 - 1920x1080 (fps={120, 240})
 --camera-id=1 (front, 2304x1728, fps={15, 30})
 - 2304x1728
 - 1920x1080
 - 1280x720
'''


def test_poco_60_uses_declared_high_speed_capture_and_limits_encoder_to_60():
    caps = camera_capabilities(POCO, 'back')
    modes = phone_modes(caps, 60)
    assert modes[0].capture_fps == 120 and modes[0].output_fps == 60
    assert modes[0].high_speed and modes[0].size == (1280, 720)
    assert all(m.capture_fps == 30 and not m.high_speed for m in phone_modes(caps, 30))


def test_normal_60_and_front_fallback_keep_their_camera_sizes_separate():
    assert phone_modes(camera_capabilities(LISTING, 'back'), 60)[0].capture_fps == 60
    front = phone_modes(camera_capabilities(POCO, 'front'), 60)
    assert not any(m.high_speed for m in front)
    assert front[0].capture_fps == 60 and front[-1].output_fps == 30
    assert camera_capabilities('bad listing', 'front') is None


def test_explicit_30_is_preserved_when_camera_capability_listing_is_unavailable(monkeypatch, tmp_path):
    service, _ = configured(monkeypatch, tmp_path)
    service.phone_fps = 30
    tried = []
    def start(size, fps, timeout):
        tried.append(fps)
        service.status.ready = True
        return True
    monkeypatch.setattr(service, '_start_mode', start)
    try:
        assert service.open().ready and tried == [30]
    finally:
        service.close()


@pytest.mark.parametrize('color, expected', [((0, 74, 0), True), ((0, 0, 0), False),
                                           ((50, 160, 30), False), ((120, 120, 120), False)])
def test_bad_green_is_not_a_dark_or_normal_green_scene(color, expected):
    image = np.full((180, 320, 3), color, np.uint8)
    assert bool(broken_green_frame(image)) == expected


def test_green_scene_with_visible_texture_is_not_rejected():
    image = np.zeros((180, 320, 3), np.uint8)
    image[:, :, 1] = np.arange(320, dtype=np.uint8)
    assert not broken_green_frame(image)


def test_corrupt_startup_frames_are_not_published_and_do_not_mark_source_ready(monkeypatch):
    service = ScrcpyCameraService()
    attempt = service._attempt = _Attempt(1234)
    monkeypatch.setattr(service, '_run', lambda *a, **kw: '')
    try:
        for index in range(3):
            service._publish(attempt, DecodedVideo(np.full((180, 320, 3), (0, 74, 0), np.uint8),
                                                 1+index/30, (1920, 1080)))
        assert service.read_latest(0, 0) is None
        assert not service.status.ready and attempt.error
    finally:
        service.close()


def test_authorization_starts_adb_and_reconnects_only_the_unauthorized_phone(monkeypatch):
    calls, messages, now = [], [], [0]
    monkeypatch.setattr('rehand.camera.android.subprocess.check_output', lambda args, **kw: calls.append(args) or '')
    states = iter([[('phone', 'unauthorized')], [('phone', 'unauthorized')], [('phone', 'device')]])
    monkeypatch.setattr('rehand.camera.android.device_states', lambda adb: next(states))
    serial = wait_for_device('adb', lambda: False, lambda dt: now.__setitem__(0, now[0]+dt),
                             messages.append, clock=lambda: now[0])
    assert serial == 'phone' and messages
    assert calls == [['adb', 'start-server'], ['adb', '-s', 'phone', 'reconnect']]


@pytest.mark.parametrize('entry', ['authorization', 'device_states', 'list_adb_devices'])
def test_cold_adb_startup_survives_a_five_second_daemon_ack(monkeypatch, entry):
    """Reproduce the startup ACK arriving after the former 3-4 second limit."""
    from rehand.camera.android import device_states
    from rehand.camera.scrcpy import list_adb_devices

    def cold_command(arguments, **options):
        if options['timeout'] < 5.1:
            raise subprocess.TimeoutExpired(arguments, options['timeout'])
        return 'List of devices attached\nphone\tdevice\n'

    monkeypatch.setattr('rehand.camera.android.subprocess.check_output', cold_command)
    if entry == 'authorization':
        assert wait_for_device('adb', lambda: False, lambda _: None, lambda _: None) == 'phone'
    elif entry == 'device_states':
        assert device_states('adb') == [('phone', 'device')]
    else:
        assert list_adb_devices('adb') == ['phone']


@pytest.mark.parametrize('cancel', [False, True])
def test_authorization_timeout_and_cancel_are_bounded(monkeypatch, cancel):
    launch = MagicMock(return_value='')
    monkeypatch.setattr('rehand.camera.android.subprocess.check_output', launch)
    monkeypatch.setattr('rehand.camera.android.device_states', lambda adb: [])
    now = [0]
    with pytest.raises(RuntimeError):
        wait_for_device('adb', lambda: cancel, lambda dt: now.__setitem__(0, now[0]+dt),
                        lambda message: None, timeout=.5, clock=lambda: now[0])
    assert now[0] <= .5
    if cancel:
        launch.assert_not_called()


@pytest.mark.parametrize('value', [-1, 101, True, '30', None])
def test_invalid_release_setting_preserves_the_default(value):
    assert Settings.from_dict({'drag_release': value}).drag_release == 30


@pytest.mark.parametrize('fps', [0, 30, 60])
def test_phone_and_release_settings_round_trip(tmp_path, fps):
    settings = replace(Settings(), phone_fps=fps, drag_release=42)
    store = SettingsStore(tmp_path/'settings.json')
    store.save(settings)
    assert store.load() == settings


@pytest.mark.parametrize('value', [15, 120, True, '60'])
def test_unsupported_fps_value_is_not_silently_accepted(value):
    assert Settings.from_dict({'phone_fps': value}).phone_fps == 0


@pytest.mark.parametrize('release, ratio, opened', [(0, 1.02, True), (30, 1.20, True),
                                                  (30, 1.10, False), (100, 1.25, False)])
def test_drag_release_uses_one_boundary_for_pressed_and_opened(release, ratio, opened):
    measured = observe_gestures(tap_hand(ratio).landmarks(), already_pressed=True, dragging=True,
                               frame_aspect=4/3, drag_release=release)
    assert measured.pinch_released == opened and measured.pinch_pressed != opened


def test_smaller_release_drops_at_the_last_drag_position():
    result = system()
    try:
        for i in range(20):
            apply(result, 1.10+i/30, tap_hand(.5))
        anchor = result[3].position()
        for i in range(6):
            apply(result, 1.80+i/30, tap_hand(1.20))
        assert result[3].events == [('left_down', anchor), ('left_up', anchor)]
    finally:
        result[4].close()
        result[2].close()


def test_windows_timing_balances_requests_and_restores_original_policy(monkeypatch):
    kernel, winmm = MagicMock(), MagicMock()
    calls = []
    kernel.GetCurrentProcess.return_value = 123
    def get(handle, kind, pointer, size):
        state = ctypes.cast(pointer, ctypes.POINTER(PowerState)).contents
        state.ControlMask, state.StateMask = 2, 2
        return 1
    def set_policy(handle, kind, pointer, size):
        state = ctypes.cast(pointer, ctypes.POINTER(PowerState)).contents
        calls.append((state.ControlMask, state.StateMask))
        return 1
    kernel.GetProcessInformation.side_effect = get
    kernel.SetProcessInformation.side_effect = set_policy
    winmm.timeBeginPeriod.return_value = 0
    monkeypatch.setattr('rehand.windows_timing.ctypes.WinDLL', lambda name, **kw: kernel if name == 'kernel32' else winmm)
    lease = InputTiming()
    lease.set_active(True)
    lease.set_active(True)
    lease.set_active(False)
    lease.close()
    assert calls == [(7, 2), (2, 2)]
    winmm.timeBeginPeriod.assert_called_once_with(1)
    winmm.timeEndPeriod.assert_called_once_with(1)


def test_phone_fps_and_release_controls_apply_and_minimized_preview_is_skipped(qt, tmp_path, monkeypatch):
    service = preview_service(tmp_path)
    monkeypatch.setattr(service, 'connect_source', lambda **kwargs: None)
    window = MainWindow(service, register_hotkey=False)
    dialog = CameraPage(service)
    try:
        dialog.device_picker.setCurrentIndex(1)
        dialog.phone_fps.setCurrentIndex(dialog.phone_fps.findData(60))
        dialog.apply_camera()
        window.settings_page.release_field.slider.setValue(10)
        assert service.settings.phone_fps == 60 and service.settings.drag_release == 10
        monkeypatch.setattr(window, 'isMinimized', lambda: True)
        present = MagicMock()
        window.control_page.video.present = present
        window.refresh_state()
        present.assert_not_called()
    finally:
        dialog.close()
        window.close()


def test_model_results_and_enabled_control_continue_while_window_is_minimized(qt, tmp_path):
    from .test_application import build, wait_for
    service, mouse = build(tmp_path)
    window = MainWindow(service, register_hotkey=False)
    try:
        service.start()
        wait_for(lambda: service.latest().ready)
        service.toggle()
        wait_for(lambda: service.pipeline.last_observation_at is not None)
        observed = service.pipeline.last_observation_at
        window.showMinimized()
        qt.processEvents()
        wait_for(lambda: service.pipeline.last_observation_at > observed+.12)
        assert window.isMinimized() and service.latest().enabled
        assert service._input_timing.active
    finally:
        window.close()
