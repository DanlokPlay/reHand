import hashlib
import threading
from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest
from rehand.clock import monotonic
from .test_application import wait_for

from rehand.hand.landmarker import AsyncHandLandmarker, DEFAULT_HAND_MODEL


def bare_adapter():
    adapter = object.__new__(AsyncHandLandmarker)
    adapter._external_callback = None
    adapter._lock = threading.RLock()
    adapter._latest = None
    adapter._pending = {}
    adapter._pending_order = deque()
    return adapter


def result(x=0.5, score=0.9):
    points = [SimpleNamespace(x=x, y=0.5, z=0.0) for _ in range(21)]
    category = SimpleNamespace(score=score, category_name="Right", display_name="")
    return SimpleNamespace(hand_landmarks=[points], handedness=[[category]])


def test_official_hand_landmarker_model_is_present_and_verified():
    digest = hashlib.sha256(DEFAULT_HAND_MODEL.read_bytes()).hexdigest()

    assert digest == "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"


def test_callback_preserves_source_timestamp_and_adapts_landmarks():
    adapter = bare_adapter()
    adapter._pending[1500] = 1.456
    adapter._pending_order.append(1500)

    before = monotonic()
    adapter._on_result(result(), None, 1500)
    packet = adapter.latest()

    assert packet is not None
    assert packet.source_timestamp == 1.456
    assert before <= packet.completed_at <= monotonic()
    assert packet.hands[0].confidence == 0.9
    assert len(packet.hands[0].landmarks.landmark) == 21
    assert packet.hands[0].handedness.classification[0].label == "Right"


def test_older_callback_cannot_replace_newer_result():
    adapter = bare_adapter()
    adapter._pending.update({1000: 1.0, 1100: 1.1})
    adapter._pending_order.extend((1000, 1100))
    adapter._on_result(result(x=0.6), None, 1100)
    adapter._on_result(result(x=0.2), None, 1000)

    assert adapter.latest().source_timestamp == 1.1
    assert adapter.latest().hands[0].landmarks.landmark[0].x == 0.6


def test_worker_replaces_waiting_frame_and_dispatches_it_without_another_submit(monkeypatch):
    entered, finish = threading.Event(), threading.Event()
    calls = []
    class Native:
        closed = 0
        def detect_for_video(self,image,stamp):
            calls.append((stamp,int(image.numpy_view()[0,0,0])))
            if len(calls) == 1:
                entered.set()
                assert finish.wait(2)
            return result()
        def close(self): self.closed += 1
    native = Native()
    monkeypatch.setattr('rehand.hand.landmarker.mp.tasks.vision.HandLandmarker.create_from_options',lambda options:native)
    adapter = AsyncHandLandmarker()
    try:
        adapter.submit(np.full((32,32,3),1,np.uint8),1)
        assert entered.wait(1)
        adapter.submit(np.full((32,32,3),2,np.uint8),1.03)
        newest = np.full((32,32,3),3,np.uint8)
        adapter.submit(newest,1.06)
        newest[:] = 99
        finish.set()
        wait_for(lambda: adapter.latest() is not None and adapter.latest().source_timestamp == 1.06)
        assert calls == [(1000,1),(1060,3)]
        assert adapter.submit(newest,1.03) == -1
    finally:
        finish.set()
        adapter.close()
        assert adapter.wait_closed(1)
    assert native.closed == 1 and adapter.latest() is None


def test_worker_close_discards_waiting_frame_and_late_result(monkeypatch):
    entered, finish = threading.Event(), threading.Event()
    calls = []
    class Native:
        def detect_for_video(self,image,stamp):
            calls.append(stamp)
            entered.set()
            assert finish.wait(2)
            return result()
        def close(self): pass
    monkeypatch.setattr('rehand.hand.landmarker.mp.tasks.vision.HandLandmarker.create_from_options',lambda options:Native())
    adapter = AsyncHandLandmarker()
    try:
        adapter.submit(np.zeros((32,32,3),np.uint8),1)
        assert entered.wait(1)
        adapter.submit(np.zeros((32,32,3),np.uint8),1.03)
        adapter.close()
        assert not adapter.wait_closed(.01)
        assert not adapter.available
    finally:
        finish.set()
        adapter.close()
        assert adapter.wait_closed(1)
    assert calls == [1000] and adapter.latest() is None


def test_worker_error_is_observable_and_can_be_retried(monkeypatch):
    class Native:
        calls = 0
        def detect_for_video(self,image,stamp):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError('model failed')
            return result()
        def close(self): pass
    monkeypatch.setattr('rehand.hand.landmarker.mp.tasks.vision.HandLandmarker.create_from_options',lambda options:Native())
    adapter = AsyncHandLandmarker()
    frame = np.zeros((32,32,3),np.uint8)
    try:
        adapter.submit(frame,1)
        wait_for(lambda: adapter._error is not None)
        with pytest.raises(RuntimeError,match='model failed'):
            adapter.submit(frame,1.03)
        adapter.submit(frame,1.06)
        wait_for(lambda: adapter.latest() is not None)
        assert adapter.latest().source_timestamp == 1.06
    finally:
        adapter.close()
        assert adapter.wait_closed(1)


def test_fresh_image_mode_uses_detect_and_keeps_source_timestamps(monkeypatch):
    modes=[]
    class Native:
        def detect(self,image): return result()
        def close(self): pass
    def create(options):
        modes.append(options.running_mode)
        return Native()
    monkeypatch.setattr('rehand.hand.landmarker.mp.tasks.vision.HandLandmarker.create_from_options',create)
    adapter=AsyncHandLandmarker(static_image_mode=True)
    try:
        adapter.submit(np.zeros((32,32,3),np.uint8),1.2)
        wait_for(lambda:adapter.latest() is not None)
        assert adapter.latest().source_timestamp==1.2
        assert modes[0].name=='IMAGE'
    finally:
        adapter.close()
        assert adapter.wait_closed(1)


def test_invalidate_revokes_inflight_result_and_preserves_next_frame_timestamp(monkeypatch):
    entered, finish = threading.Event(), threading.Event()
    calls = []
    class Native:
        def detect_for_video(self, image, stamp):
            calls.append(stamp)
            if len(calls) == 1:
                entered.set()
                assert finish.wait(2)
            return result()
        def close(self): pass
    monkeypatch.setattr('rehand.hand.landmarker.mp.tasks.vision.HandLandmarker.create_from_options',
                        lambda options: Native())
    adapter = AsyncHandLandmarker()
    try:
        frame = np.zeros((32, 32, 3), np.uint8)
        adapter.submit(frame, 1.)
        assert entered.wait(1)
        adapter.invalidate()
        finish.set()
        wait_for(lambda: len(calls) == 1 and not adapter._pending)
        assert adapter.latest() is None
        adapter.submit(frame, 1.04)
        wait_for(lambda: adapter.latest() is not None)
        assert adapter.latest().source_timestamp == 1.04
        assert calls == [1000, 1040]
    finally:
        finish.set(); adapter.close()
        assert adapter.wait_closed(1)


def test_full_frame_and_crop_have_separate_video_memory_and_one_call_per_frame(monkeypatch):
    from .test_simple_pipeline import OPEN
    natives, calls = [], []
    class Native:
        closed = 0
        def __init__(self):
            self.index = len(natives)
            natives.append(self)
        def detect_for_video(self, image, stamp):
            calls.append((self.index, stamp))
            return SimpleNamespace(hand_landmarks=[OPEN.landmarks().landmark],
                handedness=[[SimpleNamespace(category_name='Right', score=.9)]])
        def close(self): self.closed += 1
    monkeypatch.setattr('rehand.hand.landmarker.mp.tasks.vision.HandLandmarker.create_from_options',
                        lambda options: Native())
    adapter = AsyncHandLandmarker(region_tracking=True)
    try:
        frame = np.zeros((480, 640, 3), np.uint8)
        for at in (1., 1.04):
            adapter.submit(frame, at)
            wait_for(lambda: adapter.latest() is not None and adapter.latest().source_timestamp == at)
        adapter.invalidate()
        adapter.submit(frame, 1.08)
        wait_for(lambda: adapter.latest() is not None and adapter.latest().source_timestamp == 1.08)
        assert calls == [(0, 1000), (1, 1040), (0, 1080)]
        assert len(natives) == 2
    finally:
        adapter.close()
        assert adapter.wait_closed(1)
    assert [native.closed for native in natives] == [1, 1]


def test_cancellation_during_result_conversion_cannot_publish_old_packet():
    adapter = bare_adapter()
    adapter._condition = threading.Condition(adapter._lock)
    adapter._input_generation = 0
    adapter._queued = None
    adapter._pending[1000] = 1.
    adapter._pending_order.append(1000)
    calls = []
    original = adapter._landmark_list
    def convert(points):
        adapter.invalidate()
        return original(points)
    adapter._landmark_list = convert
    adapter._external_callback = calls.append
    adapter._on_result(result(), None, 1000)
    assert adapter.latest() is None and not calls
