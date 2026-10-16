import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')

from pathlib import Path
import threading

import pytest
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QTimer

from rehand.hand.cursor import ScreenRect
from rehand.settings import Settings
from tests.test_application import wait_for
from experiments.selective_redetection.smoke import SyntheticModel, SyntheticSources
from .service import CameraPair, RoleService
from .smoke import make_pair
from .ui import DualCameraDialog, RoleSettingsDialog
from . import ui as ui_module

SCREEN=ScreenRect(0,0,1920,1080)


def ready_pair(pair,window):
    pair.start()
    wait_for(lambda:all(s.latest().ready for s in pair.services))
    window.refresh_state()
    wait_for(lambda:all(s.latest().tracking == 'TRACKED' for s in pair.services))
    window.refresh_state()


def test_source_roles_and_memory_settings_cannot_be_swapped():
    original=Settings(source='scrcpy',skeleton=False,camera_mode='smooth_bright')
    pair=CameraPair(*(RoleService(SCREEN,role,settings=original,sources=SyntheticSources(),model_factory=SyntheticModel)
                      for role in ('camera','scrcpy')))
    try:
        assert pair.local.settings.source == 'camera' and pair.phone.settings.source == 'scrcpy'
        assert all(s.settings.skeleton for s in pair.services)
        pair.local.set_settings(source='scrcpy',camera_mode='smooth')
        pair.phone.set_settings(source='camera',facing='back')
        assert pair.local.settings.source == 'camera' and pair.phone.settings.source == 'scrcpy'
        assert original.source == 'scrcpy' and not original.skeleton
    finally:pair.close();assert pair.wait_closed(3)


@pytest.mark.parametrize('size',[(900,640),(1180,820)])
def test_two_independent_views_modes_counters_and_cleanup(size):
    app=QApplication.instance() or QApplication([])
    pair=make_pair(SCREEN);window=DualCameraDialog(pair)
    try:
        window.resize(*size);window.show();app.processEvents()
        ready_pair(pair,window)
        assert all(s.mode == 'trial' for s in pair.services)
        pair.local.virtual.click();pair.phone.virtual.double_click()
        window.refresh_state();app.processEvents()
        assert 'Клики 1' in window.local_actions.text() and 'Двойные 0' in window.local_actions.text()
        assert 'Клики 0' in window.phone_actions.text() and 'Двойные 1' in window.phone_actions.text()
        for widget in (window.video,window.secondary_video,window.screen,window.score,window.phone_actions):
            assert widget.isVisible()
            assert window.rect().contains(widget.mapTo(window,widget.rect().topLeft()))
            assert window.rect().contains(widget.mapTo(window,widget.rect().bottomRight()))
        output=os.environ.get('REHAND_DUAL_CAPTURE_DIR')
        if output and size==(1180,820):
            Path(output).mkdir(parents=True,exist_ok=True)
            assert window.grab().save(str(Path(output)/'two-cameras.png'))
        for s in pair.services:s.virtual.left_down()
        window.mode_selector.setCurrentIndex(0)
        assert all(s.mode == 'original' and not s.virtual.left_pressed for s in pair.services)
        assert all(s.pipeline.landmarker.mode == 'original' for s in pair.services)
        window.reset_task()
        assert all(not s.virtual.since(0) for s in pair.services)
    finally:
        window.close();pair.close();assert pair.wait_closed(3)
        assert all(s.pipeline.landmarker.closed == 1 for s in pair.services)


def test_phone_failure_does_not_stop_local_camera():
    app=QApplication.instance() or QApplication([])
    class FailedSources(SyntheticSources):
        def candidates(self,settings):raise RuntimeError('Телефон недоступен')
    pair=CameraPair(RoleService(SCREEN,'camera',settings=Settings(),sources=SyntheticSources(),model_factory=SyntheticModel),
                    RoleService(SCREEN,'scrcpy',settings=Settings(),sources=FailedSources(),model_factory=SyntheticModel))
    window=DualCameraDialog(pair)
    try:
        pair.start()
        wait_for(lambda:pair.local.latest().ready and bool(pair.phone.latest().error))
        window.refresh_state()
        before=pair.local.latest().frame_sequence
        wait_for(lambda:pair.local.latest().frame_sequence>before+2)
        assert pair.local.virtual is not None and pair.phone.virtual is None
        assert not pair.local.latest().error
        window.refresh_state()
        assert 'Телефон недоступен' in window.phone_reason.text()
    finally:window.close();pair.close();assert pair.wait_closed(3)


def test_slow_phone_does_not_block_local_pipeline():
    app=QApplication.instance() or QApplication([])
    entered,finish=threading.Event(),threading.Event()
    class SlowModel(SyntheticModel):
        def submit(self,frame,timestamp):
            entered.set()
            assert finish.wait(3)
            super().submit(frame,timestamp)
    pair=CameraPair(RoleService(SCREEN,'camera',settings=Settings(),sources=SyntheticSources(),model_factory=SyntheticModel),
                    RoleService(SCREEN,'scrcpy',settings=Settings(),sources=SyntheticSources(),model_factory=SlowModel))
    window=DualCameraDialog(pair)
    try:
        pair.start();assert entered.wait(1)
        wait_for(lambda:pair.local.latest().ready)
        before=pair.local.latest().frame_sequence
        wait_for(lambda:pair.local.latest().frame_sequence>before+2)
    finally:
        finish.set();window.close();pair.close();assert pair.wait_closed(3)


def test_configuration_cancels_both_and_resumes_fresh_virtual_tests(monkeypatch):
    app=QApplication.instance() or QApplication([])
    pair=make_pair(SCREEN);window=DualCameraDialog(pair)
    class Dialog:
        def __init__(self,selected,parent):assert selected is pair.phone
        def exec(self):
            assert all(s._configuration_depth == 1 for s in pair.services)
            assert all(not s.virtual.left_pressed and not s.pipeline.controller.state.enabled for s in pair.services)
            return 0
    monkeypatch.setattr(ui_module,'RoleSettingsDialog',Dialog)
    try:
        ready_pair(pair,window)
        for s in pair.services:s.virtual.left_down()
        window.configure(pair.phone)
        assert all(s.virtual is None for s in pair.services)
        window.refresh_state()
        assert all(s.virtual is not None and s.pipeline.controller.state.enabled for s in pair.services)
        assert all(not s.virtual.left_pressed for s in pair.services)
    finally:window.close();pair.close();assert pair.wait_closed(3)


def test_settings_dialog_keeps_role_fixed():
    app=QApplication.instance() or QApplication([])
    pair=make_pair(SCREEN)
    try:
        for service in pair.services:
            dialog=RoleSettingsDialog(service)
            try:
                assert not dialog.source.isEnabled()
                assert dialog.source.currentData() == service.role
            finally:dialog.close();dialog.deleteLater()
        app.processEvents()
    finally:pair.close();assert pair.wait_closed(3)


def test_real_modal_phone_settings_close_and_restore_both_local_tests():
    app=QApplication.instance() or QApplication([])
    pair=make_pair(SCREEN);window=DualCameraDialog(pair)
    try:
        ready_pair(pair,window)
        def accept_settings():
            dialog=app.activeModalWidget()
            assert isinstance(dialog,RoleSettingsDialog)
            dialog.accept()
        QTimer.singleShot(50,accept_settings)
        window.configure(pair.phone)
        window.refresh_state()
        assert all(s.virtual is not None and s.pipeline.controller.state.enabled for s in pair.services)
    finally:window.close();pair.close();assert pair.wait_closed(3)


def test_initial_loading_is_distinguished_from_missing_hand():
    app=QApplication.instance() or QApplication([])
    finish=threading.Event()
    def delayed_model():
        assert finish.wait(3)
        return SyntheticModel()
    pair=CameraPair(*(RoleService(SCREEN,role,settings=Settings(),sources=SyntheticSources(),model_factory=delayed_model)
                      for role in ('camera','scrcpy')))
    window=DualCameraDialog(pair)
    try:
        pair.start()
        wait_for(lambda:all(s.latest().frame is not None for s in pair.services))
        window.refresh_state()
        assert window.reason.text() == window.phone_reason.text() == 'Загружаем распознавание'
        finish.set()
        wait_for(lambda:all(s.latest().ready for s in pair.services))
        window.refresh_state()
        wait_for(lambda:all(s.pipeline.last_result_at is not None for s in pair.services))
        window.refresh_state()
        assert 'Загружаем' not in window.reason.text()+window.phone_reason.text()
    finally:finish.set();window.close();pair.close();assert pair.wait_closed(3)
