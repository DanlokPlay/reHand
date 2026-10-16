import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')

import json
from pathlib import Path
import threading
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtTest import QTest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from rehand.clock import monotonic
from rehand.hand.cursor import AbsolutePalmMapper, ScreenRect
from rehand.hand.runtime import HandInputRuntime
from rehand.hand.simple_pipeline import SimpleHandPipeline
from rehand.settings import Settings
from tests.support import Sample, SnapshotLandmarker
from tests.test_application import wait_for
from .live_model import LiveLandmarker
from .live_pipeline import LivePipeline
from .live_service import EventMouse, InputEvent, MemorySettings
from .live_tasks import DoubleClickRules, TaskState
from .live_ui import LiveTestDialog
from . import live_ui as ui_module
from .recovery import Decision
from .smoke import make_service,open_hand

SCREEN = ScreenRect(0,0,1920,1080)


class Feed(SnapshotLandmarker):
    def set_mode(self,mode):
        self.packet = None
    def quality_for(self,timestamp):
        return Decision(None,True,True)


def test_original_mode_preserves_current_pipeline_on_all_176_reference_frames():
    fixture = json.loads(Path('tests/fixtures/simple_absolute_baseline.json').read_text(encoding='utf-8'))
    # Reuse the reference's complete samples, not the personal video.
    samples = [Sample.from_dict(row) for row in fixture['frames']]
    outputs = []
    for kind in (SimpleHandPipeline,LivePipeline):
        model = Feed()
        now = [0.0]
        mouse = EventMouse(ScreenRect(*fixture['screen']),clock=lambda:now[0])
        mouse.move_to(*fixture['initial_position'])
        pipeline = kind(model,AbsolutePalmMapper(ScreenRect(*fixture['screen'])),clock=lambda:now[0])
        pipeline.reset(mouse.position(),now=0)
        runtime = HandInputRuntime(pipeline,mouse,clock=lambda:now[0])
        rows = []
        try:
            for sample in samples:
                now[0] = sample.timestamp
                model.feed(sample)
                output = pipeline.process(np.zeros((sample.height,sample.width,3),np.uint8),sample.timestamp,mouse.position())
                runtime.apply(output,runtime.epoch,now=sample.timestamp)
                rows.append((mouse.position(),output.cursor_position,output.commands,output.session.state,output.enabled))
        finally:
            runtime.close();pipeline.close()
        outputs.append(rows)
    assert len(outputs[0]) == 176
    assert outputs[0] == outputs[1]


def test_trial_preserves_one_bad_finger_frame_during_real_pipeline_drag():
    fixture = json.loads(Path('tests/fixtures/simple_absolute_baseline.json').read_text(encoding='utf-8'))
    model = Feed()
    quality = [Decision(None,True,True)]
    model.quality_for = lambda timestamp:quality[0]
    now = [0.0]
    mouse = EventMouse(SCREEN,clock=lambda:now[0])
    pipeline = LivePipeline(model,AbsolutePalmMapper(SCREEN),clock=lambda:now[0])
    pipeline.set_mode('trial')
    pipeline.reset(mouse.position(),now=0)
    runtime = HandInputRuntime(pipeline,mouse,clock=lambda:now[0])
    pressed_sample = None
    try:
        for row in fixture['frames']:
            sample = Sample.from_dict(row)
            now[0] = sample.timestamp
            model.feed(sample)
            output = pipeline.process(sample.frame(),sample.timestamp,mouse.position())
            runtime.apply(output,runtime.epoch,now=sample.timestamp)
            if mouse.left_pressed:
                pressed_sample = sample
                break
        assert pressed_sample is not None
        quality[0] = Decision(None,True,False,reason='unconfirmed')
        sample = Sample(pressed_sample.timestamp+1/30,pressed_sample.width,pressed_sample.height,pressed_sample.hands)
        now[0] = sample.timestamp
        model.feed(sample)
        output = pipeline.process(sample.frame(),sample.timestamp,mouse.position())
        runtime.apply(output,runtime.epoch,now=sample.timestamp)
        assert mouse.left_pressed
        assert 'left_up' not in [event.type for event in mouse.since(0)]
        # A continuous unreliable interval is bounded and must cancel, not click.
        for i in range(1,6):
            later = Sample(sample.timestamp+i/30,sample.width,sample.height,sample.hands)
            now[0] = later.timestamp
            model.feed(later)
            output = pipeline.process(later.frame(),later.timestamp,mouse.position())
            runtime.apply(output,runtime.epoch,now=later.timestamp)
        assert not mouse.left_pressed
    finally:
        runtime.close();pipeline.close()


def test_switch_revokes_result_computed_before_mode_change(monkeypatch):
    entered,finish = threading.Event(),threading.Event()
    natives = []
    class Native:
        closed = 0
        def detect_for_video(self,image,stamp):
            if len(natives)==1:
                entered.set()
                assert finish.wait(3)
            hand = open_hand()
            return SimpleNamespace(hand_landmarks=[hand.landmarks.landmark],handedness=[])
        def detect(self,image):
            return SimpleNamespace(hand_landmarks=[],handedness=[])
        def close(self):
            self.closed += 1
    def create(options):
        native = Native();natives.append(native);return native
    monkeypatch.setattr('rehand.hand.landmarker.mp.tasks.vision.HandLandmarker.create_from_options',create)
    model = LiveLandmarker()
    try:
        model.submit(np.zeros((32,32,3),np.uint8),1)
        assert entered.wait(1)
        model.set_mode('trial')
        assert model.latest() is None
        model.submit(np.zeros((32,32,3),np.uint8),2)
        finish.set()
        wait_for(lambda:model.latest() is not None)
        assert model.latest().source_timestamp == 2
        assert model.quality_for(1).reason == 'unavailable'
    finally:
        finish.set();model.close()
        assert model.wait_closed(2)
    assert all(n.closed==1 for n in natives)


def test_events_are_bounded_and_cancellation_is_distinct_from_release():
    mouse = EventMouse(SCREEN)
    mouse.left_down();mouse.release_all()
    assert [e.type for e in mouse.since(0)] == ['left_down','cancel']
    for _ in range(300):mouse.click()
    assert len(mouse.since(0)) == 256


def test_failed_model_recreation_still_completes_worker_cleanup(monkeypatch):
    class Native:
        closed = 0
        def close(self):self.closed += 1
    native = Native()
    count = [0]
    def create(options):
        count[0] += 1
        if count[0] > 1:
            raise RuntimeError('recreation failed')
        return native
    monkeypatch.setattr('rehand.hand.landmarker.mp.tasks.vision.HandLandmarker.create_from_options',create)
    model = LiveLandmarker()
    try:
        model.set_mode('trial')
        model.submit(np.zeros((32,32,3),np.uint8),1)
        wait_for(lambda:model._error is not None)
        with pytest.raises(RuntimeError,match='recreation failed'):
            model.submit(np.zeros((32,32,3),np.uint8),2)
    finally:
        model.close()
        assert model.wait_closed(1)
    assert native.closed == 1


def test_screen_coordinates_match_physical_primary_monitor_on_scaled_desktop():
    from .launch import screen_for_monitors
    monitors = [SimpleNamespace(x=0,y=0,width=1280,height=720,is_primary=False),
                SimpleNamespace(x=-1920,y=-50,width=1920,height=1080,is_primary=True)]
    assert screen_for_monitors(monitors) == ScreenRect(-1920,-50,1920,1080)


@pytest.mark.parametrize('interval,delta,expected',[(.2,(1,1),True),(.7,(0,0),False),(.2,(3,0),False)])
def test_pair_of_clicks_obeys_windows_time_and_rectangle(interval,delta,expected):
    a=InputEvent(1,'click',1,(960,540))
    b=InputEvent(2,'click',1+interval,(960+delta[0],540+delta[1]))
    task=TaskState(SCREEN,DoubleClickRules(.55,4,4));task.reset('double')
    task.event(a);task.event(b)
    assert task.successes == int(expected)


def test_drag_requires_grab_on_object_and_release_in_destination():
    task=TaskState(SCREEN);task.reset('drag')
    task.event(InputEvent(1,'left_down',1,(576,540)))
    task.motion((1440,540))
    task.event(InputEvent(2,'left_up',2,(1440,540)))
    assert task.successes == 1
    task.event(InputEvent(3,'left_down',3,(576,540)))
    task.event(InputEvent(4,'cancel',4,(1440,540)))
    assert task.successes == 1 and task.drag_offset is None


def test_memory_settings_never_write_user_file(tmp_path):
    store=MemorySettings(Settings())
    value=Settings(camera_mode='smooth')
    store.save(value)
    assert store.load()==value and not list(tmp_path.iterdir())


def test_source_dialog_restarts_local_test_after_configuration(monkeypatch):
    app=QApplication.instance() or QApplication([])
    service=make_service(SCREEN)
    window=LiveTestDialog(service,rules=DoubleClickRules())
    class Dialog:
        def __init__(self,*args):pass
        def exec(self):
            assert service._configuration_depth == 1
            assert not service.pipeline.controller.state.enabled
            return 0
    monkeypatch.setattr(ui_module,'SettingsDialog',Dialog)
    try:
        service.start();wait_for(lambda:service.latest().ready)
        window.refresh_state()
        assert service.virtual is not None
        service.virtual.left_down()
        window.show_settings()
        assert service.virtual is None
        window.refresh_state()
        assert service.virtual is not None and not service.virtual.left_pressed
        assert service.pipeline.controller.state.enabled
    finally:
        window.close();service.close();assert service.wait_closed(3)


@pytest.mark.parametrize('size',[(900,640),(1180,820)])
def test_live_dialog_modes_reset_drag_and_keep_cursor_visible(tmp_path,size):
    app=QApplication.instance() or QApplication([])
    service=make_service(SCREEN)
    window=LiveTestDialog(service,rules=DoubleClickRules())
    try:
        service.start()
        wait_for(lambda:service.latest().ready)
        wait_for(lambda:service.latest().frame is not None)
        wait_for(lambda:service.latest().tracking == 'TRACKED')
        window.resize(*size);window.show();app.processEvents();window.refresh_state()
        assert service.virtual is not None
        wait_for(lambda:service.latest().tracking == 'TRACKED')
        window.refresh_state();app.processEvents()
        assert window.task_state.task == 'double' and service.mode == 'trial'
        assert 'большим и средним' in window.instruction.text()
        output=os.environ.get('REHAND_UI_CAPTURE_DIR')
        if output and size==(1180,820):
            Path(output).mkdir(parents=True,exist_ok=True)
            assert window.grab().save(str(Path(output)/'middle-double.png'))
        window.mode_selector.setCurrentIndex(0)
        assert 'два коротких щипка' in window.instruction.text()
        service.virtual.left_down()
        window.mode_selector.setCurrentIndex(1)
        assert service.mode == 'trial' and not service.virtual.left_pressed
        window.task_selector.setCurrentIndex(2)
        window.refresh_state();app.processEvents()
        assert window.task_state.task == 'drag'
        assert 'Согните четыре пальца' not in window.reason.text()
        for widget in (window.video,window.screen,window.mode_selector,window.score):
            assert widget.isVisible()
            assert window.rect().contains(widget.mapTo(window,widget.rect().topLeft()))
            assert window.rect().contains(widget.mapTo(window,widget.rect().bottomRight()))
        assert not window.grab().isNull()
        output=os.environ.get('REHAND_UI_CAPTURE_DIR')
        if output and size==(1180,820):
            Path(output).mkdir(parents=True,exist_ok=True)
            assert window.grab().save(str(Path(output)/'live-trial.png'))
    finally:
        window.close();service.close()
        assert service.wait_closed(3)
