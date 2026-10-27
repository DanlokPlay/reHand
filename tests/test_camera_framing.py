import threading
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest

from rehand.camera.framing import FULL_FRAME, crop_frame, validated_region
from rehand.camera.phone_modes import camera_capabilities, phone_modes
from rehand.camera.scrcpy import query_phone_capabilities
from rehand.settings import Settings, SettingsStore
from rehand.sources import SourceManager
from rehand.ui.camera_region import CameraRegionDialog, RegionEditor
from rehand.ui.camera_page import CameraPage
from .test_native_ui import qt, preview_service
from .test_phone_control import POCO
from .test_scrcpy import configured
from .test_application import build, wait_for, Model


@pytest.mark.parametrize('value', [None, [0, 0, .05, 1], [-.1, 0, 1, 1], [0, 0, 1, 2],
                                 [0, 0, float('nan'), 1], [False, 0, 1, 1], ['0', 0, 1, 1]])
def test_invalid_camera_region_defaults_to_full_frame(value):
    assert validated_region(value) == FULL_FRAME


@pytest.mark.parametrize('zoom', [False, .1, 5, float('inf'), '2'])
def test_invalid_zoom_defaults_to_one(zoom):
    assert Settings.from_dict({'phone_zoom': zoom}).phone_zoom == 1


def test_phone_settings_round_trip_without_replacing_webcam_resolution(tmp_path):
    settings = replace(Settings(), resolution=(640, 480), phone_resolution=(1920, 1088), phone_zoom=.75,
                       phone_front_region=(.1, .2, .9, 1), phone_back_region=(.3, .1, .8, .9))
    store = SettingsStore(tmp_path/'settings.json')
    store.save(settings)
    assert store.load() == settings
    assert settings.active_phone_region == settings.phone_front_region
    assert replace(settings, facing='back').active_phone_region == settings.phone_back_region


def test_selected_phone_size_is_preserved_when_60_requires_a_fallback():
    caps = camera_capabilities(POCO, 'back')
    modes = phone_modes(caps, 60, (1920, 1080))
    assert modes[0].high_speed and modes[0].capture_fps == 120
    assert all(m.size == (1920, 1080) for m in modes)
    modes = phone_modes(caps, 60, (4624, 3472))
    assert modes[-1].output_fps == 30 and all(m.size == (4624, 3472) for m in modes)


def test_failing_explicit_resolution_never_silently_opens_another(monkeypatch, tmp_path):
    source, _ = configured(monkeypatch, tmp_path)
    source.resolution = (1024, 768)
    monkeypatch.setattr(source, '_software_mode', lambda: None)
    attempts = []
    monkeypatch.setattr(source, '_start_mode', lambda size, fps, timeout: attempts.append(size) or False)
    assert not source.open().ready
    assert attempts and set(attempts) == {(1024, 768)}
    assert '1024×768' in source.status.error and 'Авто' in source.status.error


def test_metadata_query_does_not_open_camera_and_removes_only_its_temporary_server(monkeypatch):
    source = MagicMock()
    source._serial = 'phone'
    source._caps = camera_capabilities(POCO, 'back')
    source._canceled.return_value = False
    monkeypatch.setattr('rehand.camera.scrcpy.ScrcpyCameraService', lambda **kw: source)
    assert query_phone_capabilities('back', threading.Event()) == ('phone', source._caps)
    source._prepare_device.assert_called_once()
    source._list_sizes.assert_called_once()
    source.open.assert_not_called()
    source.close.assert_called_once()


def test_canceled_or_old_inventory_cannot_replace_current_phone(monkeypatch):
    sources = SourceManager()
    current = camera_capabilities(POCO, 'back')
    sources._record_phone('back', 'current', current)
    cancel = threading.Event()
    def query(facing, event):
        event.set()
        return 'old', current
    monkeypatch.setattr('rehand.sources.query_phone_capabilities', query)
    sources.refresh_phone('back', cancel)
    assert sources._phone_serial == 'current'
    assert (1280, 720) in sources.phone_sizes('back')


def test_crop_preserves_pixels_and_aspect():
    image = np.arange(100*200*3).reshape(100, 200, 3)
    assert np.array_equal(crop_frame(image, (.1, .2, .8, .9)), image[20:90, 20:160])
    assert crop_frame(image, FULL_FRAME).shape == image.shape


@pytest.mark.parametrize('mirror', [False, True])
def test_region_drag_accounts_for_letterbox_and_mirror(qt, mirror):
    editor = RegionEditor(FULL_FRAME, mirror)
    editor.resize(600, 500)
    editor.present(np.zeros((200, 400, 3), np.uint8))
    editor.show()
    qt.processEvents()
    rect = editor.image_rect()
    assert rect.y() == 100
    QTest.mousePress(editor, Qt.LeftButton, pos=rect.topLeft().toPoint())
    target = QPoint(round(rect.left()+.2*rect.width()), round(rect.top()+.3*rect.height()))
    QTest.mouseMove(editor, target)
    QTest.mouseRelease(editor, Qt.LeftButton, pos=target)
    assert editor.region == pytest.approx((0, .3, .8, 1) if mirror else (.2, .3, 1, 1))
    # Moving a rectangle preserves its size and stays in the frame.
    before = editor.region
    center = editor.selection_rect().center().toPoint()
    QTest.mousePress(editor, Qt.LeftButton, pos=center)
    QTest.mouseMove(editor, QPoint(center.x()-40, center.y()-30))
    QTest.mouseRelease(editor, Qt.LeftButton, pos=QPoint(center.x()-40, center.y()-30))
    assert editor.region[2]-editor.region[0] == pytest.approx(before[2]-before[0])
    assert editor.region[3]-editor.region[1] == pytest.approx(before[3]-before[1])
    editor.close()


def test_region_draft_cancel_apply_and_reset(qt, tmp_path):
    service = preview_service(tmp_path)
    service._frame = service._full_frame = service.snapshot.frame
    original = service.settings
    dialog = CameraRegionDialog(service)
    dialog.editor.region = (.2, .2, .8, .9)
    dialog.reject()
    assert service.settings == original and not service.latest().enabled
    dialog = CameraRegionDialog(service)
    dialog.editor.region = (.2, .2, .8, .9)
    dialog.apply()
    assert service.settings.phone_front_region == (.2, .2, .8, .9)
    assert service.settings.phone_back_region == FULL_FRAME
    dialog = CameraRegionDialog(service)
    dialog.reset()
    dialog.apply()
    assert service.settings.phone_front_region == FULL_FRAME
    service.close()


def test_phone_controls_apply_resolution_and_zoom_together(qt, tmp_path):
    service = preview_service(tmp_path)
    service.connect_source = lambda **kwargs: None
    dialog = CameraPage(service)
    try:
        dialog.device_picker.setCurrentIndex(1)
        dialog.resolution.addItem('1280 × 720', (1280, 720))
        dialog.resolution.setCurrentIndex(dialog.resolution.count()-1)
        dialog.zoom_field.slider.setValue(150)
        dialog.apply_camera()
        assert service.settings.phone_resolution == (1280, 720)
        assert service.settings.phone_zoom == 1.5
        assert service.settings.resolution is None
    finally:
        dialog.close()
        service.close()


def test_preview_and_model_receive_the_same_crop_and_region_change_pauses(tmp_path):
    shapes = []
    class CaptureModel(Model):
        def submit(self, frame, timestamp):
            shapes.append(frame.shape)
            super().submit(frame, timestamp)
    service, _ = build(tmp_path, model_factory=CaptureModel)
    service.set_settings(source='scrcpy', phone_front_region=(.25, .2, .75, .8))
    try:
        service.start()
        wait_for(lambda: bool(shapes) and service.latest().frame is not None)
        state = service.latest()
        assert state.full_frame.shape == (480, 640, 3)
        assert state.frame.shape == shapes[-1] == (288, 320, 3)
        service.toggle()
        assert service.latest().enabled
        service.set_settings(phone_front_region=(0, 0, .5, 1))
        assert not service.latest().enabled
        wait_for(lambda: service.latest().frame.shape[:2] == (480, 320))
        assert not service.latest().full_frame.flags.writeable
    finally:
        service.close()
