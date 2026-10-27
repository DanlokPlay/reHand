from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import threading
import time

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QLabel, QPushButton

from rehand.camera.history import ModeHistory, ModeRecord, phone_key
from rehand.camera.phone_modes import PhoneMode
from rehand.camera_catalog import CameraCatalog
from rehand.camera_selection import CameraDraft, presets
from rehand.settings import Settings
from rehand.ui.main_window import MainWindow
from .test_native_ui import qt, preview_service
from .test_application import wait_for


def test_history_round_trip_and_order_prefer_measured_modes(tmp_path):
    path = tmp_path/'modes.json'
    history = ModeHistory(path)
    history.remember('camera', ModeRecord(3840,2160,30,0,False,'Повреждённый поток',30,updated=1))
    history.remember('camera', ModeRecord(1280,720,60,59.7,True,capture_fps=120,high_speed=True,updated=2))
    history = ModeHistory(path)
    profiles = (PhoneMode((3840,2160),30,30), PhoneMode((1920,1080),30,30), PhoneMode((1280,720),120,60,True))
    assert history.ordered('camera',profiles) == (profiles[2], profiles[1], profiles[0])
    assert 'private-phone-serial' not in phone_key('private-phone-serial','front')
    assert len(history.records('camera')) == 2


def test_explicit_60_is_not_preempted_by_a_remembered_30():
    history = ModeHistory()
    history.remember('camera', ModeRecord(1920,1080,30,30,True,capture_fps=30,updated=10))
    profiles = (PhoneMode((1920,1080),30,30), PhoneMode((1280,720),120,60,True))
    assert history.ordered('camera', profiles,60)[0].output_fps == 60


def test_history_corruption_does_not_break_startup(tmp_path):
    path=tmp_path/'modes.json'
    for data in ('{invalid','[]','{"devices":{"bad":[{"width":0}]}}'):
        path.write_text(data)
        assert ModeHistory(path).records('bad') == ()


def test_camera_draft_cancel_does_not_publish_or_change_other_preferences():
    settings=replace(Settings(),scroll_speed=9,phone_zoom=1.5)
    draft=CameraDraft(settings)
    draft.update(source='scrcpy',phone_resolution=(1280,720))
    assert draft.dirty and settings.source == 'camera'
    assert 'scroll_speed' not in draft.changes()
    draft=CameraDraft(settings)
    assert not draft.dirty
    assert settings.phone_zoom == 1.5


def test_presets_distinguish_measured_and_declared_modes():
    settings=replace(Settings(),source='scrcpy')
    rows=(ModeRecord(1280,720,60,59.8,True),ModeRecord(1920,1080,30,30,True))
    choices=presets(settings,rows)
    assert next(p for p in choices if p.key=='last').resolution == (1280,720)
    assert next(p for p in choices if p.key=='smooth').fps == 60
    assert next(p for p in choices if p.key=='quality').resolution == (1920,1080)
    choices=presets(settings,sizes=((1280,720),))
    assert all('проверено' not in p.title for p in choices)
    assert 'проверить' in next(p.title for p in choices if p.key=='smooth')


@pytest.mark.parametrize('state,expected', [('unauthorized','unauthorized'),('offline','offline')])
def test_inventory_reports_permission_without_opening_a_camera(state, expected):
    queried=[]
    sources=SimpleNamespace(devices=(),phone_devices=lambda:[('phone',state)],
                            refresh_phone=lambda *args:queried.append(args))
    catalog=CameraCatalog(sources)
    try:
        catalog.refresh(phone=True)
        wait_for(lambda:not catalog.latest().busy)
        assert catalog.latest().phone_state==expected and not queried
    finally:
        catalog.close()


def test_closed_inventory_discards_late_results():
    entered, finish=threading.Event(),threading.Event()
    def devices():
        entered.set()
        finish.wait(2)
        return [('phone','device')]
    queried=[]
    sources=SimpleNamespace(devices=(),phone_devices=devices,refresh_phone=lambda *args:queried.append(args))
    catalog=CameraCatalog(sources)
    catalog.refresh(phone=True)
    assert entered.wait(1)
    revision=catalog.latest().revision
    catalog.close()
    finish.set()
    assert catalog.wait_closed(1)
    assert catalog.latest().revision==revision and not queried


def test_webcam_inventory_never_queries_android():
    calls = []
    def phone():
        raise AssertionError('Webcam discovery must not start ADB')
    sources = SimpleNamespace(devices=(), refresh=lambda: calls.append('webcams'), phone_devices=phone)
    catalog = CameraCatalog(sources)
    try:
        catalog.refresh(phone=False)
        wait_for(lambda: not catalog.latest().busy)
        assert calls == ['webcams'] and not catalog.latest().error
        assert catalog.latest().phone_state == 'unknown'
    finally:
        catalog.close()


def test_automatic_camera_selection_stays_automatic_after_success(tmp_path):
    from .test_application import build, Sources, Source
    service, _ = build(tmp_path, Sources(Source('webcam')))
    try:
        service.start()
        wait_for(lambda: service.latest().ready)
        assert service.settings.source == 'camera' and service.settings.camera_id == ''
        assert service.connected_settings.camera_id == 'webcam'
    finally:
        service.close()


def test_repeated_inventory_serializes_queries_and_discards_superseded_work():
    entered, finish = threading.Event(), threading.Event()
    calls = []
    def devices():
        calls.append(len(calls))
        entered.set()
        finish.wait(2)
        return [('phone', 'device')]
    queried = []
    sources = SimpleNamespace(devices=(), phone_devices=devices,
                              refresh_phone=lambda facing, cancel: queried.append(facing))
    catalog = CameraCatalog(sources)
    try:
        catalog.refresh('front', phone=True)
        assert entered.wait(1)
        catalog.refresh('back', phone=True)
        catalog.refresh('front', phone=True)
        assert len(calls) == 1
        finish.set()
        wait_for(lambda: not catalog.latest().busy)
        assert calls == [0, 1] and queried == ['front']
        assert catalog.latest().facing == 'front'
    finally:
        finish.set()
        catalog.close()


def test_saved_device_and_resolution_select_by_value_and_manual_opens(qt, tmp_path):
    from rehand.camera.models import CameraDevice
    service = preview_service(tmp_path)
    device_id = ''.join(['usb:', 'camera-one'])
    service.sources.devices = (CameraDevice(device_id, 0, 1400, 'USB Camera'),)
    service.settings = replace(service.settings, camera_id=''.join(['usb:', 'camera-one']),
                               resolution=tuple([1280, 720]), video_preset='manual')
    window = MainWindow(service, register_hotkey=False)
    try:
        window.show()
        page = window.camera_page
        assert page.device_picker.currentText() == 'USB Camera'
        assert page.device_picker.count() == 3
        assert page.resolution.currentData() == (1280, 720)
        page.device_picker.setCurrentIndex(next(i for i in range(page.device_picker.count()) if page.device_picker.itemData(i)==('scrcpy','')))
        assert page.device_picker.currentText() == 'Телефон Android'
        window.show_settings()
        assert page.manual_panel.isVisible()
    finally:
        window.close()


def test_recovery_returns_the_most_recent_working_camera_and_keeps_gesture_settings(tmp_path):
    from .test_application import build, Source, Sources
    service, _ = build(tmp_path, Sources(Source('A'), Source('B'), Source(fail=True), Source('B')))
    try:
        service.start()
        wait_for(lambda: service.latest().ready)
        assert service.connected_settings.camera_id == 'A'
        service.apply_camera(dict(camera_id='B', resolution=(1280, 720)))
        wait_for(lambda: service.latest().ready and service.latest().source_name == 'B')
        service.apply_camera(dict(camera_id='C', resolution=(3840, 2160)))
        wait_for(lambda: bool(service.latest().error))
        service.set_settings(pinch_slowdown=12)
        service.restore_source()
        wait_for(lambda: service.latest().ready)
        assert service.settings.camera_id == 'B' and service.settings.resolution == (1280, 720)
        assert service.settings.pinch_slowdown == 12
        assert not service.latest().enabled
    finally:
        service.close()


def test_main_screen_has_information_and_one_shared_settings_window(qt, tmp_path):
    window = MainWindow(preview_service(tmp_path), register_hotkey=False)
    try:
        window.show()
        qt.processEvents()
        assert not hasattr(window, 'pages') and not hasattr(window, 'nav_buttons')
        for control in (window.control_page.video, window.control_page.cursor_screen, window.settings_button):
            assert control.isVisible()
        assert not window.camera_page.device_picker.isVisible()
        assert not window.settings_dialog.isVisible()
        window.show_settings()
        qt.processEvents()
        assert window.settings_dialog.isVisible() and window.control_page.video.isVisible()
        assert window.camera_page.resolution.isVisible()
        assert window.settings_page.area_selector.isVisible()
        assert window.settings_page.slowdown_field.slider.isVisible()
        assert window.settings_page.release_field.slider.isVisible()
        assert window.settings_page.scroll_field.slider.isVisible()
        assert not hasattr(window.settings_dialog, 'addons')
        assert window.camera_page.device_picker.isVisible()
        assert not hasattr(window, 'addons_dialog')
        buttons = [item.text() for item in window.findChildren(QPushButton) if item.isVisible()]
        assert 'Дополнительно' not in buttons and 'Надстройки' not in buttons
        window.settings_dialog.reject()
        assert not window.settings_dialog.isVisible()
        window.show_help()
        assert window.help_dialog.isVisible()
        window.help_dialog.close()
    finally:
        window.close()


def test_camera_edits_cancel_apply_once_and_never_reconnect_on_navigation(qt,tmp_path):
    service=preview_service(tmp_path)
    calls=[]
    service.connect_source=lambda **kwargs:calls.append(kwargs)
    window=MainWindow(service,register_hotkey=False)
    try:
        page=window.camera_page
        window.show()
        window.show_settings()
        phone = next(i for i in range(page.device_picker.count()) if page.device_picker.itemData(i)==('scrcpy',''))
        page.device_picker.setCurrentIndex(phone)
        assert len(calls)==1 and service.settings.source=='scrcpy'
        page.zoom_field.slider.setValue(150)
        assert len(calls)==1 and service.settings.phone_zoom==1
        page.cancel_draft()
        assert page.draft.value.source=='scrcpy' and service.settings.phone_zoom==1
        page.zoom_field.slider.setValue(150)
        page.apply_camera()
        assert len(calls)==2 and service.settings.source=='scrcpy' and service.settings.phone_zoom==1.5
        for _ in range(2):
            window.show_settings()
            window.settings_dialog.close()
        assert len(calls)==2
    finally:
        window.close()


def test_quiet_button_has_real_hover_pressed_and_disabled_feedback(qt,tmp_path):
    window=MainWindow(preview_service(tmp_path),register_hotkey=False)
    try:
        window.show()
        qt.processEvents()
        item=window.help_button
        QTest.mouseMove(window,window.rect().bottomLeft())
        qt.processEvents()
        def color():
            pix=item.grab().toImage()
            return pix.pixelColor(round(pix.width()*.25),round(pix.height()*.5)).rgba()
        normal=color()
        QTest.mouseMove(item,item.rect().center())
        qt.processEvents()
        hover=color()
        assert hover!=normal
        QTest.mousePress(item,Qt.LeftButton)
        qt.processEvents()
        assert color()!=hover
        # Prevent the Help click from opening a modal dialog at release.
        item.setEnabled(False)
        QTest.mouseRelease(item,Qt.LeftButton)
        assert item.cursor().shape()==Qt.ArrowCursor
    finally:
        window.close()


def test_gesture_check_from_settings_ends_configuration_and_uses_virtual_mouse(qt, tmp_path):
    from .test_application import build
    service, mouse = build(tmp_path)
    window = MainWindow(service, register_hotkey=False)
    try:
        service.start()
        wait_for(lambda: service.latest().ready)
        window.show()
        window.show_settings()
        assert service._configuration_depth == 1
        QTest.mouseClick(window.settings_dialog.test_button, Qt.LeftButton)
        qt.processEvents()
        assert not window.settings_dialog.isVisible()
        assert service._configuration_depth == 0
        assert window.test_dialog.isVisible() and service.latest().testing
        window.test_dialog.close()
        qt.processEvents()
        assert not service.latest().enabled and not service.latest().testing
        assert not mouse.left_pressed and not mouse.moves
    finally:
        window.close()


def test_camera_choice_can_replace_a_pending_connection(qt, tmp_path, monkeypatch):
    from rehand.camera.models import CameraDevice
    service = preview_service(tmp_path)
    service.sources.devices = (CameraDevice('A', 0, 1400, 'Camera'), CameraDevice('B', 1, 1400, 'Camera'))
    calls = []
    service.connect_source = lambda **kwargs: calls.append(service.settings.camera_id)
    monkeypatch.setattr(type(service), 'connecting', property(lambda _: True))
    window = MainWindow(service, register_hotkey=False)
    try:
        picker = window.camera_page.device_picker
        for identity in ('A', 'B'):
            picker.setCurrentIndex(next(index for index in range(picker.count())
                                        if picker.itemData(index) == ('camera', identity)))
        assert calls == ['A', 'B'] and service.settings.camera_id == 'B'
        titles = [picker.itemText(index) for index in range(picker.count())]
        assert 'Camera · 1' in titles and 'Camera · 2' in titles
    finally:
        window.close()
