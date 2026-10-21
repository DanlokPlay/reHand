import threading
import time
from rehand.clock import monotonic
from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest

from rehand.application import ApplicationService
from rehand.camera.models import CapturedFrame
from rehand.hand.cursor import ScreenRect
from rehand.hand.landmarker import AsyncHandLandmarker, LandmarkPacket, LandmarkedHand
from types import SimpleNamespace
from rehand.hand.cursor import AbsolutePalmMapper
from rehand.hand.runtime import HandInputRuntime
from rehand.hand.simple_pipeline import SimpleHandPipeline
from rehand.settings import Settings, SettingsStore
from rehand.state import CameraStatus
from .support import FakeMouse, Sample, SnapshotLandmarker, demo_samples


OPEN = next(demo_samples(1)).hands[0]


class Model:
    def __init__(self):
        self.packet = None
        self.closed = 0

    def submit(self, frame, timestamp):
        self.packet = LandmarkPacket(timestamp, round(timestamp*1000), (LandmarkedHand(OPEN.landmarks(),OPEN.category(),1),))

    def latest(self, after=-1):
        return self.packet if self.packet and self.packet.source_timestamp>after else None

    def close(self):
        self.closed += 1


class Source:
    def __init__(self, name='Test camera', gate=None, fail=False):
        self.status = CameraStatus(ready=not fail, device_name=name, device_id=name, width=640,height=480,fps=30,
                                   error='Camera failure' if fail else None)
        self.gate = gate
        self.sequence = 0
        self.closed = 0
        self.stop_frames = False

    def open(self):
        if self.gate:
            self.gate.wait(2)
        return self.status

    def read_latest(self, sequence, timeout=.04):
        time.sleep(.02)
        if self.stop_frames:
            return None
        self.sequence += 1
        return CapturedFrame(self.sequence,monotonic(),np.zeros((480,640,3),np.uint8))

    def close(self):
        self.closed += 1


class Sources:
    devices = ()

    def __init__(self, *sources):
        self.queue = list(sources)
        self.opened = []

    def candidates(self, settings):
        source = self.queue.pop(0) if self.queue else Source()
        self.opened.append(source)
        return (source,)

    def record(self, status):
        pass

    def formats(self, device_id):
        return ()


def wait_for(predicate, timeout=2):
    deadline = monotonic()+timeout
    while monotonic()<deadline:
        if predicate():
            return
        time.sleep(.01)
    assert predicate(), 'Background operation did not complete'


def build(tmp_path, sources=None, model_factory=Model):
    mouse = FakeMouse()
    service = ApplicationService(ScreenRect(-100,0,1920,1080),mouse,
                                 store=SettingsStore(tmp_path/'settings.json'),sources=sources or Sources(),
                                 model_factory=model_factory)
    return service,mouse


def test_start_pause_virtual_test_and_close_preserve_input_boundaries(tmp_path):
    source = Source()
    service,mouse = build(tmp_path,Sources(source))
    try:
        service.start()
        wait_for(lambda: service.latest().ready and service.latest().tracking=='TRACKED')
        assert not service.latest().enabled and not mouse.moves
        assert not service.latest().frame.flags.writeable
        with pytest.raises(FrozenInstanceError):
            service.latest().enabled = True
        service.toggle()
        wait_for(lambda: len(mouse.moves)>0)
        service.pause()
        movements = len(mouse.moves)
        time.sleep(.08)
        assert len(mouse.moves)==movements and not service.latest().enabled
        sequence = service.latest().frame_sequence
        assert service.begin_test()
        wait_for(lambda: service.latest().frame_sequence>sequence+3)
        assert service.latest().testing and service.latest().enabled
        assert len(mouse.moves)==movements
        assert service.latest().cursor==service.virtual.position()
        service.virtual.left_down()
        service.end_test()
        assert not service.latest().testing and not service.latest().enabled
        assert service.runtime.mouse is mouse and not mouse.left_pressed
    finally:
        service.close()
    service.close()
    assert service.closed and source.closed
    assert service.wait_closed(.5)


def test_source_switch_cancels_late_open_and_clears_old_frame(tmp_path):
    gate = threading.Event()
    old, new = Source('Old',gate),Source('New')
    service,mouse = build(tmp_path,Sources(old,new))
    try:
        service.start()
        wait_for(lambda: service.sources.opened)
        service.connect_source()
        assert service.latest().frame is None and not service.latest().enabled
        gate.set()
        wait_for(lambda: service.latest().ready and service.latest().source_name=='New')
        assert old.closed and not service.latest().enabled
    finally:
        gate.set()
        service.close()


def test_phone_connection_receives_cancellation_before_open_and_stops_on_switch(tmp_path):
    entered, canceled = threading.Event(), threading.Event()
    class CancelableSource(Source):
        def set_cancel_event(self, event): self.cancel = event
        def open(self):
            entered.set()
            assert self.cancel.wait(2)
            canceled.set()
            return self.status
    service, _ = build(tmp_path, Sources(CancelableSource('Phone'), Source('New camera')))
    try:
        service.start()
        assert entered.wait(1)
        service.connect_source()
        assert canceled.wait(1)
        wait_for(lambda: service.latest().ready and service.latest().source_name == 'New camera')
        assert not service.latest().enabled
    finally:
        service.close()
        assert service.wait_closed(1)


def test_phone_frame_detail_native_size_and_incoming_fps_are_kept_separate(tmp_path):
    class Phone(Source):
        def read_latest(self, sequence, timeout=.04):
            time.sleep(.02)
            self.sequence += 1
            return CapturedFrame(self.sequence, monotonic(), np.zeros((720, 1280, 3), np.uint8), (3840, 2160))
    phone = Phone('Phone camera')
    phone.status.width, phone.status.height, phone.status.fps = 3840, 2160, 60
    models = []
    class SizeModel(Model):
        def submit(self, frame, timestamp):
            self.shape = frame.shape
            super().submit(frame, timestamp)
    def create():
        models.append(SizeModel())
        return models[-1]
    service, _ = build(tmp_path, Sources(phone), model_factory=create)
    service.set_settings(source='scrcpy')
    try:
        service.start()
        wait_for(lambda: service.latest().ready and service.latest().tracking == 'TRACKED')
        assert models[0].shape == (720, 1280, 3)
        assert service.latest().source_size == (3840, 2160)
        assert service.latest().camera_fps == 60
        assert not service.latest().enabled
    finally:
        service.close()
        assert service.wait_closed(1)


def test_source_failure_retry_and_missing_frames_do_not_auto_enable(tmp_path):
    good = Source()
    service,mouse = build(tmp_path,Sources(Source(fail=True),good))
    try:
        service.start()
        wait_for(lambda: bool(service.latest().error))
        assert not service.latest().ready and not mouse.moves
        service.connect_source()
        wait_for(lambda: service.latest().ready and service.latest().tracking=='TRACKED')
        assert not service.latest().enabled
        service.toggle()
        wait_for(lambda: mouse.moves)
        mouse.left_pressed = True
        service.pipeline.controller.state.mouse_pressed = True
        good.stop_frames = True
        wait_for(lambda: not mouse.left_pressed)
        wait_for(lambda: bool(service.latest().error))
        assert service.latest().frame is None and service.latest().camera_fps==0
        assert not service.latest().enabled
    finally:
        service.close()


def test_model_error_can_be_retried_and_settings_are_saved(tmp_path):
    attempts = []
    def factory():
        attempts.append(1)
        if len(attempts)==1:
            raise RuntimeError('broken model')
        return Model()
    service,mouse = build(tmp_path,model_factory=factory)
    try:
        service.start()
        wait_for(lambda: 'broken model' in service.latest().error)
        service.connect_source()
        wait_for(lambda: service.latest().ready)
        assert len(attempts)==2 and not service.latest().enabled
        service.set_settings(scroll_speed=12,skeleton=False)
        try:
            wait_for(lambda: service.store.load().scroll_speed==12)
        except AssertionError:
            pytest.fail(f'Settings: {service.settings!r}; loaded: {service.store.load()!r}; notice: {service.latest().notice!r}')
        assert not service.store.load().skeleton
    finally:
        service.close()


def test_settings_validate_corruption_and_preserve_independent_preferences(tmp_path):
    store = SettingsStore(tmp_path/'settings.json')
    store.path.write_text('{broken')
    assert store.load()==Settings()
    settings = Settings.from_dict({'scroll_speed':True,'inverse_x':'yes','resolution':[-1,480],'source':'kinect'})
    assert settings==Settings()
    saved = Settings(scroll_speed=13,skeleton=False,resolution=(1280,720),facing='back',source='scrcpy')
    store.save(saved)
    assert store.load()==saved and not store.path.with_suffix('.json.tmp').exists()


def test_atomic_settings_save_retries_windows_read_lock(monkeypatch,tmp_path):
    import rehand.settings as settings_module
    store=SettingsStore(tmp_path/'settings.json')
    store.save(Settings())
    original=settings_module.os.replace
    attempts=[]
    def replace_file(source,target):
        attempts.append(1)
        if len(attempts)<3:
            raise PermissionError('Windows file is temporarily open')
        return original(source,target)
    monkeypatch.setattr(settings_module.os,'replace',replace_file)
    store.save(Settings(scroll_speed=12))
    assert len(attempts)==3 and store.load().scroll_speed==12
    assert not list(tmp_path.glob('settings-*.tmp'))


def test_inference_frequency_is_visible_without_detecting_a_hand(tmp_path):
    class EmptyModel(Model):
        def submit(self,frame,timestamp):
            self.packet=LandmarkPacket(timestamp,round(timestamp*1000),())
    service,mouse=build(tmp_path,model_factory=EmptyModel)
    try:
        service.start()
        wait_for(lambda: service.latest().model_fps>0)
        assert service.latest().tracking=='LOST'
        assert service.latest().observation_age_ms is None
        assert service.latest().camera_fps>0 and not service.latest().enabled
    finally:
        service.close()


@pytest.mark.parametrize('latency', [.16,.25])
def test_recognition_rate_does_not_drop_to_zero_when_control_data_expires(tmp_path,latency):
    clock = [10.0]
    service = ApplicationService(ScreenRect(0,0,1920,1080),FakeMouse(),
        store=SettingsStore(tmp_path/'settings.json'),sources=Sources(),clock=lambda:clock[0])
    model = SnapshotLandmarker()
    service.pipeline = SimpleHandPipeline(model,AbsolutePalmMapper(service.screen),clock=service.clock)
    service.pipeline.controller.state.enabled = False
    service.runtime = HandInputRuntime(service.pipeline,service.mouse,clock=service.clock)
    service._source_ready = True
    try:
        for index in range(20):
            captured = 10+index/13
            clock[0] = captured+latency
            sample = Sample(captured,640,480,(OPEN,))
            model.feed(sample)
            model.packet = replace(model.packet,completed_at=clock[0])
            service.pipeline.process(sample.frame(),captured,service.mouse.position(),now=clock[0])
        clock[0] += .04  # Control data is stale; a result still arrived only 40 ms ago.
        service._publish_locked()
        assert 12.9 < service.latest().model_fps < 13.1
        assert len(service.latest().landmarks) == (21 if latency == .16 else 0)
        assert not service.latest().enabled
        assert not service.mouse.moves
        clock[0] += 1.01
        service._publish_locked()
        assert service.latest().model_fps == 0
    finally:
        service.close()
        assert service.wait_closed(.5)


def test_skeleton_stays_visible_between_slow_worker_results(monkeypatch,tmp_path):
    class Native:
        def detect_for_video(self,image,stamp):
            time.sleep(.065)
            category = SimpleNamespace(score=.95,category_name='Right',display_name='')
            return SimpleNamespace(hand_landmarks=[OPEN.landmarks().landmark],handedness=[[category]])
        def close(self): pass
    monkeypatch.setattr('rehand.hand.landmarker.mp.tasks.vision.HandLandmarker.create_from_options',lambda options:Native())
    service,mouse = build(tmp_path,model_factory=AsyncHandLandmarker)
    try:
        service.start()
        wait_for(lambda: len(service.latest().landmarks) == 21)
        for _ in range(50):
            assert len(service.latest().landmarks) == 21
            time.sleep(.01)
        assert not service.latest().enabled and not mouse.moves
    finally:
        service.close()
        assert service.wait_closed(1)


def test_close_during_initialization_waits_for_unattached_model_worker(monkeypatch,tmp_path):
    factory_entered, factory_finish = threading.Event(), threading.Event()
    closing, close_finish = threading.Event(), threading.Event()
    class Native:
        def close(self):
            closing.set()
            assert close_finish.wait(2)
    monkeypatch.setattr('rehand.hand.landmarker.mp.tasks.vision.HandLandmarker.create_from_options',lambda options:Native())
    def factory():
        factory_entered.set()
        assert factory_finish.wait(2)
        return AsyncHandLandmarker()
    service,mouse = build(tmp_path,model_factory=factory)
    try:
        service.start()
        assert factory_entered.wait(1)
        service.close()
        factory_finish.set()
        assert closing.wait(1)
        assert not service.wait_closed(.02)
    finally:
        factory_finish.set()
        close_finish.set()
        service.close()
        assert service.wait_closed(1)
    assert service.pipeline is None and not mouse.moves
