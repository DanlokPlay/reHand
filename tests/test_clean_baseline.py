"""The control baseline has one measured pose source and no addon activation."""
from dataclasses import asdict
import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rehand.hand.landmarker import AsyncHandLandmarker
from rehand.settings import Settings, SettingsStore
from rehand.ui.main_window import MainWindow
from .test_application import Model, build, wait_for
from .test_native_ui import qt, preview_service
from .test_partial_palm import feed
from .test_visible_contact import system, contact, close
from .test_simple_pipeline import OPEN


def test_legacy_addon_settings_are_ignored_and_not_saved(tmp_path):
    path = tmp_path/'settings.json'
    path.write_text(json.dumps(dict(camera_id='camera:1',scroll_speed=8,hand_refiner=True,finger_flow=True)),encoding='utf8')
    store = SettingsStore(path)
    settings = store.load()
    assert settings.camera_id == 'camera:1' and settings.scroll_speed == 8
    assert 'hand_refiner' not in asdict(settings) and 'finger_flow' not in asdict(settings)
    store.save(settings)
    assert 'hand_refiner' not in path.read_text() and 'finger_flow' not in path.read_text()


def test_application_does_not_call_legacy_model_addon_hooks(tmp_path):
    class LegacyModel(Model):
        def configure_addons(self, *args):
            raise AssertionError('Removed addon hook called')
    service, mouse = build(tmp_path, model_factory=LegacyModel)
    try:
        service.start()
        wait_for(lambda: service.latest().ready)
        assert not hasattr(service.pipeline,'finger_input')
        assert not hasattr(service.pipeline,'release_guard')
        assert not hasattr(service.pipeline,'continuity')
        service.set_settings(hand_refiner=True,finger_flow=True)
        assert not hasattr(service.settings,'hand_refiner')
        assert not hasattr(service.latest(),'finger_landmarks')
    finally:
        service.close()
        assert service.wait_closed(3)
        service._settings_writer.shutdown(wait=True)


def test_default_landmarker_uses_one_full_frame_video_context(monkeypatch):
    instances, sizes = [], []
    class Native:
        closed = False
        def detect_for_video(self, image, stamp):
            sizes.append(image.numpy_view().shape)
            return NS(hand_landmarks=[],handedness=[])
        def close(self): self.closed = True
    def factory(options):
        native = Native()
        instances.append(native)
        return native
    monkeypatch.setattr('rehand.hand.landmarker.mp.tasks.vision.HandLandmarker.create_from_options',factory)
    model = AsyncHandLandmarker()
    try:
        assert not model.region_tracking and model._region_landmarker is None
        assert not hasattr(model,'addons') and not hasattr(model,'guarded_release')
        for at in (1.,1.04,1.08):
            model.submit(np.zeros((720,1280,3),np.uint8),at)
            wait_for(lambda:model.latest() is not None and model.latest().source_timestamp==at)
            assert model.last_profile['region'] == (0,0,1280,720)
        assert len(instances)==1 and sizes==[(360,640,3)]*3
    finally:
        model.close()
        assert model.wait_closed(2)
    assert instances[0].closed


@pytest.mark.parametrize('flags',[[],['--visible-contact'],['--guarded-release','--stable-tracking','--full-frame-tracking']])
def test_launcher_has_one_contact_mode_even_with_legacy_flags(qt,monkeypatch,flags):
    from rehand import app
    selected = []
    class Observed(Exception): pass
    def service(screen,mouse,**options):
        selected.append(options)
        raise Observed
    monkeypatch.setenv('REHAND_NO_INPUT','1')
    monkeypatch.setattr(app.sys,'argv',['reHand',*flags])
    monkeypatch.setattr(app,'get_monitors',lambda:[NS(x=0,y=0,width=1920,height=1080,is_primary=True)])
    monkeypatch.setattr(app,'ApplicationService',service)
    with pytest.raises(Observed): app.run()
    assert selected == [{'visible_contact':True}]


def test_large_measured_opening_uses_original_release_timing():
    result = system()
    try:
        for i in range(12): feed(result,1.10+i/30,contact())
        assert result[3].actions == ['left_down']
        feed(result,1.5,OPEN)
        feed(result,1.54,OPEN)
        assert result[3].left_pressed
        feed(result,1.58,OPEN)
        assert result[3].actions == ['left_down','left_up']
        assert not result[3].left_pressed
    finally:
        close(result)


def test_settings_show_only_active_controls(qt,tmp_path):
    from PySide6.QtWidgets import QCheckBox
    service = preview_service(tmp_path)
    window = MainWindow(service,register_hotkey=False)
    try:
        window.show()
        window.refresh_state()
        assert window.control_page.video.landmarks == service.latest().landmarks
        window.show_settings()
        qt.processEvents()
        assert not hasattr(window.settings_dialog,'addons')
        texts = [control.text() for control in window.settings_dialog.findChildren(QCheckBox)]
        assert 'Показывать точки руки' in texts and 'Зеркальное движение' in texts
        assert not any('RTMPose' in text or 'Сопровождение' in text for text in texts)
    finally:
        window.close()
