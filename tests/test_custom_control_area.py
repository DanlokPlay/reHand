from dataclasses import replace
import os
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QFont, QFontDatabase

from rehand.config import (COMPACT_CONTROL_AREA, EXPANDED_CONTROL_AREA,
                           area_from_margins, area_margins, validated_control_area)
from rehand.hand.cursor import AbsolutePalmMapper, PalmPose, ScreenRect
from rehand.settings import Settings, SettingsStore
from rehand.ui.control_area import ControlAreaDialog, area_values
from rehand.ui.main_window import MainWindow
from .test_application import build, wait_for


@pytest.fixture(scope='module')
def qt():
    app=QApplication.instance() or QApplication([])
    font=Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts/segoeui.ttf'
    if font.exists():
        QFontDatabase.addApplicationFont(str(font))
        app.setFont(QFont('Segoe UI',10))
    return app


@pytest.mark.parametrize('invalid',[None,[],[0,1,0],[-.1,.8,0,1],[0,1,0,2],
                                   [.7,.6,0,1],[0,.09,0,1],[0,1,.4,.49],
                                   [False,1,0,1],[0,float('nan'),0,1],
                                   [0,float('inf'),0,1],[0,10**400,0,1]])
def test_saved_invalid_custom_bounds_fall_back_without_losing_camera_mode(invalid):
    settings=Settings.from_dict({'control_area':'custom','custom_area':invalid,'camera_mode':'smooth_bright'})
    assert settings.active_control_area == COMPACT_CONTROL_AREA
    assert settings.camera_mode=='smooth_bright'


def test_legacy_expanded_geometry_migrates_and_user_bounds_survive_standard_roundtrip(tmp_path):
    settings=Settings.from_dict({'control_area':'expanded','inverse_x':False,'source':'scrcpy'})
    assert settings.control_area=='custom' and settings.active_control_area==EXPANDED_CONTROL_AREA
    store=SettingsStore(tmp_path/'settings.json')
    store.save(replace(settings,control_area='compact'))
    loaded=store.load()
    assert loaded.active_control_area==COMPACT_CONTROL_AREA
    assert loaded.custom_area==(.20,.83,.48,.86)
    assert replace(loaded,control_area='custom').active_control_area==EXPANDED_CONTROL_AREA
    assert loaded.source=='scrcpy' and not loaded.inverse_x


@pytest.mark.parametrize('mirror',[False,True])
def test_visible_percent_margins_roundtrip_and_minimum_size(mirror):
    area=validated_control_area((.1,.7,.2,.8))
    margins=area_margins(area,mirror)
    assert margins==pytest.approx((30,10,20,20) if mirror else (10,30,20,20))
    assert area_from_margins(*margins,mirror=mirror)==area
    assert area_from_margins(45,45,45,45,mirror=mirror) is not None
    assert area_from_margins(45,45.1,45,45,mirror=mirror) is None


@pytest.mark.parametrize('size',[(640,360),(1280,720),(720,1280)])
@pytest.mark.parametrize('mirror',[False,True])
def test_custom_area_maps_corners_center_and_clamps_independent_of_resolution(size,mirror):
    width,height=size
    mapper=AbsolutePalmMapper(ScreenRect(-100,20,1920,1080),mirror,
                              control_area=validated_control_area((.1,.7,.2,.8)))
    for x,y,expected in ((.1,.2,(0,0)),(.7,.8,(1919,1079)),(.4,.5,(960,540)),
                         (-.1,-.1,(0,0)),(1.1,1.1,(1919,1079))):
        px,py=expected
        expected=(-100+(1919-px if mirror else px),20+py)
        assert mapper.map_pose(PalmPose(x*width,y*height,50),width,height)==pytest.approx(expected,abs=1)


def test_editing_active_custom_bounds_revokes_input_even_if_mode_does_not_change(tmp_path):
    service,mouse=build(tmp_path)
    try:
        service.start()
        wait_for(lambda:service.latest().ready and service.latest().tracking=='TRACKED')
        service.set_settings(control_area='custom')
        service.toggle()
        wait_for(lambda:service.latest().enabled)
        mouse.left_down()
        token=service.runtime.begin()
        old_output=service.runtime.poll()
        source=service._source_thread
        service.set_settings(custom_area=(.1,.7,.2,.8))
        assert not service.latest().enabled and not mouse.left_pressed
        assert not service.runtime.apply(old_output,token)
        assert service.pipeline.cursor_mapper.control_area==validated_control_area((.1,.7,.2,.8))
        assert service._source_thread is source and source.is_alive()
    finally:
        service.close()
        assert service.wait_closed(1)


def test_draft_invalid_cancel_reset_and_apply_do_not_change_live_bounds_early(qt,tmp_path):
    service,mouse=build(tmp_path)
    service.set_settings(camera_mode='smooth_bright',custom_area=(.1,.7,.2,.8))
    before=service.settings
    dialog=ControlAreaDialog(service)
    try:
        dialog.fields['left'].setValue(80)
        last_valid=dialog.video.control_area
        dialog.fields['right'].setValue(30)
        assert not dialog.apply_button.isEnabled()
        assert service.settings==before and dialog.feedback.text()
        assert dialog.video.control_area==last_valid
        dialog.apply()
        assert service.settings==before
        dialog.reset_draft()
        assert dialog.video.control_area==COMPACT_CONTROL_AREA and dialog.apply_button.isEnabled()
        assert service.settings==before
        dialog.reject()
        assert service.settings==before and not dialog.timer.isActive()
    finally: dialog.close()
    applied=ControlAreaDialog(service)
    try:
        # Current mirror is true: visible left maps to the raw right boundary.
        applied.fields['left'].lineEdit().setText(applied.fields['left'].locale().toString(12.5,'f',1)+' %')
        applied.fields['right'].setValue(20)
        applied.apply()
        assert service.settings.control_area=='custom'
        assert service.settings.custom_area==pytest.approx((.2,.875,.2,.8))
        assert service.settings.camera_mode=='smooth_bright'
        assert not service.latest().enabled and not mouse.moves
        assert not applied.timer.isActive()
        wait_for(lambda:service.store.load()==service.settings)
    finally:
        applied.close()
        service.close()


def test_editor_blocks_gesture_and_hotkey_input_but_keeps_recognition_running(qt,tmp_path):
    service,mouse=build(tmp_path)
    dialog=None
    try:
        service.start()
        wait_for(lambda:service.latest().ready and service.latest().tracking=='TRACKED')
        service.toggle()
        wait_for(lambda:bool(mouse.moves))
        mouse.left_down()
        dialog=ControlAreaDialog(service)
        assert not mouse.left_pressed and service.runtime.inhibited
        count=len(mouse.moves)
        service.toggle()
        assert not service.latest().enabled
        # Emulate the controller confirming V while the camera keeps running.
        with service.pipeline.lock: service.pipeline.controller.state.enabled=True
        sequence=service.latest().frame_sequence
        wait_for(lambda:service.latest().frame_sequence>sequence+3 and service.latest().tracking=='TRACKED')
        assert not service.latest().enabled and len(mouse.moves)==count
        assert not service.begin_test()
        token=service.runtime.begin()
        old=service.runtime.poll()
        dialog.reject()
        assert not service.runtime.inhibited and not service.latest().enabled
        assert not service.runtime.apply(old,token)
    finally:
        if dialog: dialog.close()
        service.close()
        assert service.wait_closed(1)


@pytest.mark.parametrize('size',[(900,640),(1180,820)])
def test_custom_controls_fit_main_window_and_editor_at_small_size(qt,tmp_path,size):
    service,_mouse=build(tmp_path)
    service.set_settings(control_area='custom')
    window=MainWindow(service,register_hotkey=False)
    dialog=None
    try:
        window.resize(*size)
        window.show()
        window.show_settings()
        qt.processEvents()
        assert window.settings_page.area_edit_button.isVisible()
        for control in (window.settings_page.area_selector,window.settings_page.area_edit_button,window.pause_button):
            assert control.window().rect().contains(control.mapTo(control.window(),control.rect().bottomRight()))
        dialog=ControlAreaDialog(service,window)
        dialog.resize(520,460)
        dialog.show()
        qt.processEvents()
        for control in (*dialog.fields.values(),dialog.apply_button,dialog.cancel_button,dialog.reset_button):
            assert dialog.rect().contains(control.mapTo(dialog,control.rect().topLeft()))
            assert dialog.rect().contains(control.mapTo(dialog,control.rect().bottomRight()))
        assert not dialog.grab().isNull()
    finally:
        if dialog: dialog.close()
        window.close()
