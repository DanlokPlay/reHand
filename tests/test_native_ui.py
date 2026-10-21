import os
import threading
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel

from rehand.config import COMPACT_CONTROL_AREA, EXPANDED_CONTROL_AREA
from rehand.hand.cursor import ScreenRect
from rehand.presentation import ActionLabel, Snapshot, normalized_cursor
from rehand.settings import Settings, SettingsStore
from rehand.ui.widgets import CursorScreen, VideoWidget
from rehand.ui.gesture_test import GestureTestDialog
from rehand.ui.camera_page import CameraPage
from rehand.ui.main_window import MainWindow
from .test_application import build, wait_for
from .support import demo_samples


@pytest.mark.parametrize('reset',[False,True])
def test_addon_switches_release_pause_and_persist_without_camera_or_real_input(qt,tmp_path,reset):
    from .test_application import Model
    from PySide6.QtWidgets import QPushButton
    class ConfiguredModel(Model):
        def configure_addons(self,rtmpose,flow):
            self.flags = (rtmpose,flow)
    service,mouse = build(tmp_path,model_factory=ConfiguredModel)
    window = MainWindow(service,register_hotkey=False)
    try:
        service.start()
        wait_for(lambda:service.latest().ready)
        service.toggle()
        mouse.left_down()
        window.show_addons()
        dialog = window.addons_dialog
        assert not mouse.left_pressed and not service.latest().enabled
        dialog.refiner.setChecked(True)
        dialog.flow.setChecked(True)
        assert service.pipeline.landmarker.flags == (True,True)
        assert not service.latest().enabled and service.runtime.inhibited
        if reset:
            control = next(b for b in dialog.findChildren(QPushButton) if b.text()=='Выключить обе')
            QTest.mouseClick(control,Qt.LeftButton)
            assert not dialog.service.settings.hand_refiner and not dialog.service.settings.finger_flow
        dialog.accept()
        qt.processEvents()
        assert not service.latest().enabled and not service.runtime.inhibited
    finally:
        window.close()
        service.wait_closed(3)
        service._settings_writer.shutdown(wait=True)
    saved = service.store.load()
    assert (saved.hand_refiner,saved.finger_flow) == ((False,False) if reset else (True,True))


def test_video_shows_fresh_addon_points_and_distinguishes_flow_prediction(qt,tmp_path):
    service = preview_service(tmp_path)
    window = MainWindow(service,register_hotkey=False)
    try:
        points = tuple((x+.01,y) for x,y in service.snapshot.landmarks)
        service.snapshot = replace(service.snapshot,finger_landmarks=points,finger_predicted=True)
        window.refresh_state()
        assert window.control_page.video.landmarks == points
        assert window.control_page.video.predicted
        service.snapshot = replace(service.snapshot,finger_landmarks=(),finger_predicted=False)
        window.refresh_state()
        assert window.control_page.video.landmarks == service.snapshot.landmarks
        assert not window.control_page.video.predicted
    finally:
        window.close()


@pytest.fixture(scope='session')
def qt():
    app = QApplication.instance() or QApplication([])
    font = Path(os.environ.get('WINDIR','C:/Windows')) / 'Fonts/segoeui.ttf'
    if font.exists():
        QFontDatabase.addApplicationFont(str(font))
        app.setFont(QFont('Segoe UI',10))
    yield app


def preview_service(tmp_path):
    service,mouse = build(tmp_path)
    frame = np.zeros((480,640,3),np.uint8)
    frame[:]=(45,54,60)
    frame.flags.writeable=False
    hand=next(demo_samples(1)).hands[0]
    service.snapshot=Snapshot(ready=True,source_name='Тестовая камера',frame=frame,frame_sequence=1,
                              landmarks=tuple((x,y) for x,y,z in hand.points),cursor=(1084,476),
                              camera_fps=30,model_fps=27,observation_age_ms=18,tracking='TRACKED')
    mouse.position = lambda:(1084,476)
    return service


@pytest.mark.parametrize('size',[(900,640),(1180,820),(1440,900)])
def test_native_window_renders_and_keeps_controls_inside(qt,tmp_path,size):
    service=preview_service(tmp_path)
    window=MainWindow(service,register_hotkey=False)
    try:
        window.resize(*size)
        window.show()
        qt.processEvents()
        assert window.pause_button.isVisible() and window.control_page.test_button.isVisible()
        for control in (window.pause_button,window.control_page.test_button,window.control_page.video,window.control_page.cursor_screen,
                        window.control_page.scroll_field.slider):
            rect=control.rect()
            top=control.mapTo(window,rect.topLeft())
            bottom=control.mapTo(window,rect.bottomRight())
            assert window.rect().contains(top) and window.rect().contains(bottom)
        assert not window.grab().isNull()
        text=' '.join(item.text() for item in window.findChildren(QLabel))
        for removed in ('Основные жесты','Действие руки','Держите ладонь','Абсолютный простой','Настройки сохраняются'):
            assert removed not in text
        capture_directory = os.environ.get('REHAND_UI_CAPTURE_DIR')
        if size==(1180,820) and capture_directory:
            output=Path(capture_directory)/'hand-only-native.png'
            output.parent.mkdir(parents=True, exist_ok=True)
            assert window.grab().save(str(output))
        QTest.mouseClick(window.control_page.screen_toggle,Qt.LeftButton)
        assert not window.control_page.screen_body.isVisible()
        QTest.mouseClick(window.control_page.screen_toggle,Qt.LeftButton)
        assert window.control_page.screen_body.isVisible()
    finally:
        window.close()


def test_screen_coordinates_include_offsets_edges_and_outside_positions():
    screen=ScreenRect(-1920,-50,1920,1080)
    assert normalized_cursor((-1920,-50),screen)==(0,0)
    assert normalized_cursor((-1,1029),screen)==(1,1)
    assert normalized_cursor((0,500),screen) is None
    assert normalized_cursor(None,screen) is None


def test_control_feedback_distinguishes_paused_detection_pending_click_and_actual_button(qt, tmp_path):
    service = preview_service(tmp_path)
    window = MainWindow(service, register_hotkey=False)
    original = replace(service.snapshot, pinch_observed=True, pinch_available=True)
    try:
        window.show()
        # This is the user's screenshot: contact is detected but input is paused.
        service.snapshot = replace(original, enabled=False)
        window.refresh_state()
        assert window.control_page.gesture_status.text() == 'На паузе'
        assert not window.control_page.cursor_action.text()
        assert not window.control_page.cursor_screen.pressed
        # Raw detection alone is not a sent mouse action.
        service.snapshot = replace(original, enabled=True)
        window.refresh_state()
        assert not window.control_page.cursor_action.text()
        service.snapshot = replace(original, enabled=True, pinch_phase='PENDING')
        window.refresh_state()
        assert 'при отпускании' in window.control_page.gesture_status.text()
        assert not window.control_page.cursor_action.text()
        assert not window.control_page.cursor_screen.pressed
        # An internal phase without an actual down button must not claim a drag.
        service.snapshot = replace(original, enabled=True, pinch_phase='DRAGGING', pressed=False)
        window.refresh_state()
        assert not window.control_page.cursor_action.text()
        service.snapshot = replace(service.snapshot, pressed=True)
        window.refresh_state()
        assert window.control_page.cursor_action.text() == 'Перетаскивание'
        assert window.control_page.cursor_screen.pressed
        service.snapshot = replace(original, enabled=True, last_action='click', last_action_at=service.clock())
        window.refresh_state()
        assert window.control_page.cursor_action.text() == 'Клик'
        assert window.control_page.cursor_screen.clicked
    finally:
        window.close()


def test_gesture_test_scrolls_fractional_steps_without_losing_small_updates(qt, tmp_path):
    service = preview_service(tmp_path)
    dialog = GestureTestDialog(service)
    try:
        dialog.show()
        qt.processEvents()
        for index in range(1, 41):
            service.snapshot = replace(service.snapshot, scroll_steps=-index*.005,
                                       last_action='scroll', last_action_at=float(index))
            dialog.refresh_state()
        assert dialog.scroll.verticalScrollBar().value() == 9
        assert 'Прокрутка' in dialog.action.text()
    finally:
        dialog.close()
        service.close()


def test_gesture_test_shows_two_nearby_clicks_without_sending_an_extra_click(qt,tmp_path):
    service=preview_service(tmp_path)
    clock=[10.]
    service.clock=lambda:clock[0]
    dialog=GestureTestDialog(service)
    try:
        for at in (10.,10.25):
            clock[0]=at
            service.snapshot=replace(service.snapshot,last_action='click',last_action_at=at)
            dialog.refresh_state()
        assert 'Кликов: 2' in dialog.action.text() and 'Два клика подряд' in dialog.action.text()
        assert not service.mouse.moves
    finally:
        dialog.close()
        service.close()


def test_faq_blocks_hotkey_reenable_and_leaves_control_paused(qt,tmp_path):
    service,mouse=build(tmp_path)
    service.start()
    wait_for(lambda:service.latest().ready)
    window=MainWindow(service,register_hotkey=False)
    try:
        window.show()
        window.show_help()
        service.toggle()
        assert not service.latest().enabled and service.runtime.inhibited
        window.help_dialog.close()
        assert not service.latest().enabled and not service.runtime.inhibited
        assert not mouse.moves
    finally:
        window.close()


@pytest.mark.parametrize('editor',['area','region'])
def test_closing_main_window_finishes_nested_camera_and_control_editors(qt,tmp_path,editor):
    service=preview_service(tmp_path)
    if editor=='region':
        service.settings=replace(service.settings,source='scrcpy')
        service._last_source_settings=service.settings
    window=MainWindow(service,register_hotkey=False)
    try:
        window.show()
        snapshot=service.snapshot
        window.show_settings()
        service.snapshot=snapshot  # The synthetic service has no source worker.
        if editor=='area':
            window.settings_page.show_area()
            assert window.settings_page._area_dialog.isVisible()
        else:
            window.camera_page.show_region()
            assert window.camera_page._region_dialog.isVisible()
        assert service._configuration_depth==2
    finally:
        window.close()
        qt.processEvents()
    assert service._configuration_depth==0 and service.closed


def test_pinch_slowdown_slider_changes_live_saves_and_reflects_external_updates(qt, tmp_path):
    service = preview_service(tmp_path)
    window = MainWindow(service, register_hotkey=False)
    try:
        window.show()
        qt.processEvents()
        assert window.settings_page.slowdown_field.slider.minimum() == 0 and window.settings_page.slowdown_field.slider.maximum() == 100
        assert window.settings_page.slowdown_field.slider.value() == 0
        window.show_settings()
        qt.processEvents()
        assert window.settings_page.slowdown_field.slider.isVisible()
        window.settings_page.slowdown_field.slider.setFocus()
        QTest.keyClick(window.settings_page.slowdown_field.slider, Qt.Key_End)
        assert service.settings.pinch_slowdown == 100
        assert window.settings_page.slowdown_field.value_label.text() == '100'
        QTest.keyClick(window.settings_page.slowdown_field.slider, Qt.Key_Home)
        assert service.settings.pinch_slowdown == 0
        window.settings_page.slowdown_field.slider.setValue(80)
        wait_for(lambda: service.store.load().pinch_slowdown == 80)
        service.set_settings(pinch_slowdown=35)
        window.refresh_state()
        assert window.settings_page.slowdown_field.slider.value() == 35 and window.settings_page.slowdown_field.value_label.text() == '35'
        wait_for(lambda: service.store.load().pinch_slowdown == 35)
    finally:
        window.close()
    reopened = MainWindow(build(tmp_path)[0], register_hotkey=False)
    try:
        assert reopened.settings_page.slowdown_field.slider.value() == 35
    finally:
        reopened.close()


def test_settings_offer_saved_camera_mode_choice_and_connect_selected_mode(qt,tmp_path):
    service = preview_service(tmp_path)
    service.set_settings(camera_mode='smooth')
    calls=[]
    service.connect_source=lambda **kwargs:calls.append(service.settings.camera_mode)
    dialog=CameraPage(service)
    try:
        assert dialog.camera_mode.currentData()=='smooth'
        assert [dialog.camera_mode.itemData(i) for i in range(dialog.camera_mode.count())]==['auto','smooth','smooth_bright']
        dialog.camera_mode.setCurrentIndex(2)
        dialog.apply_camera()
        assert calls==['smooth_bright'] and service.settings.camera_mode=='smooth_bright'
        dialog.device_picker.setCurrentIndex(1)
        assert dialog.camera_mode.isHidden()
    finally:
        dialog.close()
        service.close()


def test_phone_source_label_shows_native_resolution_instead_of_preview_size(qt, tmp_path):
    service = preview_service(tmp_path)
    service.snapshot = replace(service.snapshot, source_name='scrcpy (Android)', source_size=(3840, 2160))
    window = MainWindow(service, register_hotkey=False)
    try:
        window.refresh_state()
        assert '3840 × 2160' in window.control_page.source.text()
        assert '640 × 480' not in window.control_page.source.text()
    finally:
        window.close()


def test_action_labels_are_stable_but_critical_events_immediate():
    label=ActionLabel()
    assert label.update('A',1)==''
    assert label.update('B',1.04)==''
    assert label.update('A',1.08)==''
    assert label.update('A',1.24)=='A'
    assert label.update('Клик',1.25,immediate=True)=='Клик'


def test_settings_and_test_dialog_render_and_virtual_target_is_local(qt,tmp_path):
    service=preview_service(tmp_path)
    settings=CameraPage(service)
    settings.show()
    qt.processEvents()
    assert settings.resolution.count()==1  # Auto, no invented supported modes.
    settings.device_picker.setCurrentIndex(1)
    assert settings.phone_fields.isVisible() and not settings.camera_mode.isVisible()
    settings.close()
    test=GestureTestDialog(service)
    test.show()
    qt.processEvents()
    QTest.mouseClick(test.screen,Qt.LeftButton,pos=test.screen.screen_rect().center().toPoint())
    assert test.screen.target is not None
    assert not service.mouse.moves
    assert not test.grab().isNull()
    test.close()
    service.close()


def test_area_selector_and_main_test_video_share_the_mapper_bounds(qt,tmp_path):
    service, mouse = build(tmp_path)
    service.start()
    window = MainWindow(service, register_hotkey=False)
    test = None
    try:
        wait_for(lambda: service.latest().ready)
        window.show()
        qt.processEvents()
        window.show_settings()
        assert window.settings_page.area_selector.currentData() == 'compact'
        assert window.control_page.video.control_area == service.pipeline.cursor_mapper.control_area == COMPACT_CONTROL_AREA
        service.set_settings(custom_area=(.20,.83,.48,.86))
        window.settings_page.area_selector.setCurrentIndex(window.settings_page.area_selector.findData('custom'))
        window.settings_dialog.close()
        window.refresh_state()
        assert window.control_page.video.control_area == service.pipeline.cursor_mapper.control_area == EXPANDED_CONTROL_AREA
        assert not service.latest().enabled and not mouse.moves
        assert service.begin_test()
        test = GestureTestDialog(service)
        test.refresh_state()
        assert test.video.control_area == EXPANDED_CONTROL_AREA
        test.close()
    finally:
        if test:
            test.close()
        window.close()


def test_video_skips_unchanged_paints_but_updates_mirror_and_hand_without_a_new_frame(qt):
    class CountedVideo(VideoWidget):
        paints = 0
        def paintEvent(self, event):
            self.paints += 1
            super().paintEvent(event)

    frame = np.zeros((100,200,3), np.uint8)
    frame[:,:100,2] = 255
    frame[:,100:,0] = 255
    frame.flags.writeable = False
    state = Snapshot(frame=frame,frame_sequence=1)
    settings = Settings()
    video = CountedVideo()
    def pixel(x,y):
        image = video.grab().toImage()
        scale = image.devicePixelRatio()
        return image.pixelColor(round(x*scale),round(y*scale)).getRgb()[:3]
    try:
        video.resize(320,180)
        video.present(state,settings)
        video.show()
        qt.processEvents()
        assert pixel(40,90) == (0,0,255)
        before = video.paints
        for _ in range(5):
            video.present(state,settings)
            qt.processEvents()
        assert video.paints == before
        settings = replace(settings,inverse_x=False)
        video.present(state,settings)
        qt.processEvents()
        assert pixel(40,90) == (255,0,0)
        background = pixel(160,42)
        state = replace(state,landmarks=((.5,.2),)*21)
        video.present(state,settings)
        qt.processEvents()
        assert pixel(160,42) != background
        video.present(replace(state,landmarks=()),settings)
        qt.processEvents()
        assert pixel(160,42) == background
    finally:
        video.close()


def test_cursor_preview_skips_unchanged_paints_and_refreshes_button_feedback(qt):
    class CountedCursor(CursorScreen):
        paints = 0
        def paintEvent(self,event):
            self.paints += 1
            super().paintEvent(event)

    cursor = CountedCursor(ScreenRect(0,0,1920,1080))
    try:
        cursor.present((960,540))
        cursor.show()
        qt.processEvents()
        before = cursor.paints
        for _ in range(5):
            cursor.present((960,540))
            qt.processEvents()
        assert cursor.paints == before
        cursor.present((960,540),pressed=True)
        qt.processEvents()
        assert cursor.paints > before and cursor.pressed
    finally:
        cursor.close()


def test_live_mouse_preview_updates_while_worker_lock_is_held_and_snapshot_is_stale(qt,tmp_path):
    service = preview_service(tmp_path)
    position = [100,150]
    service.mouse.position = lambda:tuple(position)
    window = MainWindow(service,register_hotkey=False)
    held, release, expired = threading.Event(), threading.Event(), threading.Event()
    def hold_worker():
        with service.lock:
            held.set()
            if not release.wait(2):
                expired.set()
    worker = threading.Thread(target=hold_worker)
    try:
        window.show()
        qt.processEvents()
        worker.start()
        assert held.wait(.5)
        for cursor in ((-100,0),(600,450),(1819,1079)):
            position[:] = cursor
            window.refresh_state()
            qt.processEvents()
            assert window.control_page.cursor_screen.cursor == normalized_cursor(cursor,service.screen)
            assert window.control_page.coordinates.text() == f'X {cursor[0]}   Y {cursor[1]}'
        assert not expired.is_set()
        assert service.snapshot.cursor == (1084,476)  # No camera/model publication occurred.
        assert not service.mouse.moves
    finally:
        release.set()
        worker.join(.5)
        window.close()
