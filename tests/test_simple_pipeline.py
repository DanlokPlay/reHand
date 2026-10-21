import json
import threading
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from .support import HandSample, Sample, demo_samples
from .support import SnapshotLandmarker
from rehand.hand.controller import CommandType, MouseCommand
from rehand.hand.cursor import AbsolutePalmMapper, ScreenRect
from rehand.hand.landmarker import LandmarkPacket, LandmarkedHand
from rehand.hand.landmarker import AsyncHandLandmarker
from types import SimpleNamespace
from rehand.hand.runtime import HandInputRuntime, HandWorkerPause
from rehand.hand.session import TrackingState
from rehand.hand.simple_pipeline import SimpleHandPipeline
from rehand.camera.capture import LatestFrameBuffer

from .support import FakeMouse


FIXTURE = Path(__file__).parent / "fixtures/simple_absolute_baseline.json"
FRAME = np.zeros((480, 640, 3), dtype=np.uint8)
OPEN = next(demo_samples(1)).hands[0]


def test_default_capture_and_pipeline_timestamps_are_in_the_same_time_domain():
    model = SnapshotLandmarker()
    pipeline = SimpleHandPipeline(model,AbsolutePalmMapper(ScreenRect(0,0,1920,1080)))
    try:
        pipeline.reset((500,500))
        packet = LatestFrameBuffer().publish(FRAME)
        model.feed(Sample(packet.timestamp,640,480,(OPEN,)))
        pipeline.process(packet.image,packet.timestamp,(500,500))
        assert pipeline.last_frame_at == packet.timestamp
        assert pipeline.last_timestamp == packet.timestamp
    finally:
        pipeline.close()


def test_phone_working_frame_is_not_reduced_again_to_webcam_width():
    clock, model, pipeline, mouse, runtime = build()
    try:
        clock.now = 1
        pipeline.process(np.zeros((720, 1280, 3), np.uint8), 1, mouse.position(), working_max_width=1280)
        assert model.submissions[-1][0] == (720, 1280, 3)
        clock.now = 1.04
        pipeline.process(np.zeros((1280, 720, 3), np.uint8), 1.04, mouse.position(), working_max_width=1280)
        assert model.submissions[-1][0] == (1280, 720, 3)
        clock.now = 1.08
        pipeline.process(np.zeros((720, 1280, 3), np.uint8), 1.08, mouse.position())
        assert model.submissions[-1][0] == (360, 640, 3)
    finally:
        runtime.close()
        pipeline.close()


def test_poll_consumes_completed_result_without_waiting_for_the_next_camera_frame():
    clock, model, pipeline, mouse, runtime = build()
    try:
        for captured in (1.0,1.04):
            clock.now = captured
            pipeline.process(FRAME,captured,mouse.position())
            model.feed(Sample(captured,640,480,(OPEN,)))
            clock.now = captured+.02
            runtime.poll()
            assert pipeline.last_timestamp == captured
        moves = len(mouse.moves)
        assert moves > 0
        clock.now += .01
        output = runtime.poll()
        assert not output.commands and output.cursor_position is None
        assert len(mouse.moves) == moves
    finally:
        runtime.close()
        pipeline.close()


def test_visual_hold_between_results_does_not_authorize_stale_input():
    system = build()
    acquire(system)
    clock, model, pipeline, mouse, runtime = system
    try:
        moves = len(mouse.moves)
        clock.now = 1.15
        output = runtime.poll()
        assert pipeline.visual_landmarks() is not None
        assert output.landmarks is None and output.cursor_position is None
        assert not output.commands and len(mouse.moves) == moves
        clock.now = 1.292
        assert pipeline.visual_landmarks() is None
        observe(system,2.0)
        observe(system,2.04)
        assert pipeline.visual_landmarks() is not None
        pipeline.reset(mouse.position(),now=clock.now)
        assert pipeline.visual_landmarks() is None
    finally:
        runtime.close()
        pipeline.close()


def test_pipeline_wait_closed_includes_inference_worker_cleanup(monkeypatch):
    entered, finish = threading.Event(), threading.Event()
    class Native:
        closed = False
        def detect_for_video(self,image,stamp):
            entered.set()
            assert finish.wait(2)
            return SimpleNamespace(hand_landmarks=[],handedness=[])
        def close(self): self.closed = True
    native = Native()
    monkeypatch.setattr('rehand.hand.landmarker.mp.tasks.vision.HandLandmarker.create_from_options',lambda options:native)
    model = AsyncHandLandmarker()
    pipeline = SimpleHandPipeline(model,AbsolutePalmMapper(ScreenRect(0,0,1920,1080)))
    try:
        pipeline.process(FRAME,pipeline.clock(),(500,400))
        assert entered.wait(1)
        pipeline.close()
        assert not pipeline.wait_closed(.01)
    finally:
        finish.set()
        pipeline.close()
        assert pipeline.wait_closed(1)
    assert native.closed


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


class Mouse(FakeMouse):
    def __init__(self):
        super().__init__()
        self.actions = []

    def left_down(self):
        self.actions.append("left_down")
        return super().left_down()

    def left_up(self):
        self.actions.append("left_up")
        return super().left_up()

    def click(self):
        self.actions.append("click")

    def scroll(self, amount):
        self.actions.append(("scroll", amount))

    def release_all(self):
        if self.left_pressed:
            self.left_up()


class Model(SnapshotLandmarker):
    def __init__(self):
        super().__init__()
        self.submissions = []
        self.closed_count = 0

    def submit(self, frame, timestamp):
        self.submissions.append((frame.shape, timestamp))

    def close(self):
        self.closed_count += 1


def build(model=None):
    clock = Clock()
    model = model if model is not None else Model()
    pipeline = SimpleHandPipeline(model, AbsolutePalmMapper(ScreenRect(100, -50, 1920, 1080)), clock=clock)
    mouse = Mouse()
    pipeline.reset(mouse.position(), now=0)
    runtime = HandInputRuntime(pipeline, mouse, clock=clock)
    return clock, model, pipeline, mouse, runtime


def observe(system, timestamp, *, hand=OPEN, packet_time=None):
    clock, model, pipeline, mouse, runtime = system
    clock.now = timestamp
    model.packet = LandmarkPacket(timestamp if packet_time is None else packet_time, round(timestamp * 1000),
                                  (LandmarkedHand(hand.landmarks(), hand.category(), 1.0),) if hand else ())
    return pipeline.process(FRAME, timestamp, mouse.position())


def acquire(system):
    observe(system, 1)
    output = observe(system, 1.04)
    assert output.session.state == TrackingState.TRACKED
    return output


def test_selected_algorithm_matches_frozen_pre_extraction_results():
    baseline = json.loads(FIXTURE.read_text(encoding="utf-8"))
    model = SnapshotLandmarker()
    pipeline = SimpleHandPipeline(model, AbsolutePalmMapper(ScreenRect(*baseline["screen"]), baseline["inverse_x"]))
    position = tuple(baseline["initial_position"])
    pipeline.reset(position, now=0)
    rows = []
    for value in baseline["frames"]:
        sample = Sample.from_dict(value)
        model.feed(sample)
        output = pipeline.process(sample.frame(), sample.timestamp, position, now=sample.timestamp)
        if output.cursor_position is not None:
            position = output.cursor_position
        rows.append({"timestamp": sample.timestamp, "position": list(position),
                     "state": output.session.state.value, "enabled": output.enabled,
                     "actions": [{"type": c.type.value, "amount": c.amount} for c in output.commands]})
    pipeline.close()
    # Literal results captured before extraction, not a second copy of today's implementation.
    for frame, actual, expected in zip(baseline['frames'], rows, baseline['expected']):
        assert actual['state'] == expected['state']
        assert actual['enabled'] == expected['enabled']
        # Pinch protection intentionally changes click/drag/release positions.
        # A loss holds that changed position until the hand is acquired again.
        if (frame['phase'] in ('rest', 'scroll', 'pause', 'resume')
                or frame['phase'] == 'return' and actual['state'] == 'TRACKED'):
            assert actual['position'] == expected['position']
        if frame['phase'] == 'scroll':
            continue
        assert actual['actions'] == expected['actions']


def test_asynchronous_packets_keep_their_original_age_and_are_consumed_once():
    system = build()
    acquire(system)
    clock, model, pipeline, mouse, runtime = system
    output = observe(system, 1.10, packet_time=1.06)
    assert output.observation_timestamp == 1.06
    assert output.metrics.latency_ms == pytest.approx(40)
    target = pipeline.cursor_smoother.last_move_at
    clock.now = 1.11
    repeated = pipeline.process(FRAME, 1.11, mouse.position())
    assert repeated.cursor_position is None and not repeated.commands
    assert pipeline.cursor_smoother.last_move_at == target
    output = observe(system, 1.32, packet_time=1.12)
    assert output.session.state == TrackingState.HOLD
    assert output.observation_timestamp == 1.06
    assert output.landmarks is None and output.cursor_position is None


@pytest.mark.parametrize("bad_time", [1000000.0, float("nan"), -1.0])
def test_invalid_packet_does_not_prevent_later_acquisition(bad_time):
    system = build()
    system[1].latest = lambda *_: system[1].packet
    output = observe(system, 1, packet_time=bad_time)
    assert output.session.state == TrackingState.LOST
    observe(system, 1.04)
    output = observe(system, 1.08)
    assert output.session.state == TrackingState.TRACKED


def test_reset_rejects_old_packets_and_requires_two_new_observations():
    system = build()
    acquire(system)
    clock, model, pipeline, mouse, runtime = system
    clock.now = 2
    runtime.suspend()
    runtime.resume()
    assert observe(system, 2.01, packet_time=1.99).session.state == TrackingState.LOST
    assert observe(system, 2.04).session.state == TrackingState.HOLD
    assert observe(system, 2.08).session.state == TrackingState.TRACKED


def test_hold_never_advances_smoothing_and_loss_releases_drag_once():
    system = build()
    output = acquire(system)
    clock, model, pipeline, mouse, runtime = system
    runtime.apply(output, runtime.begin())
    pipeline.controller.state.mouse_pressed = True
    mouse.left_down()
    last_move = pipeline.cursor_smoother.last_move_at
    for now in (1.05, 1.14, 1.25, 1.35):
        clock.now = now
        output = runtime.poll()
        assert output.cursor_position is None
        assert pipeline.cursor_smoother.last_move_at == last_move
        assert mouse.left_pressed
    clock.now = 1.37
    lost = runtime.poll()
    assert lost.session.state == TrackingState.LOST
    assert not mouse.left_pressed
    assert mouse.actions.count("left_up") == 1
    for now in (1.38, 1.40, 1.50):
        runtime.poll(now=now)
    assert mouse.actions.count("left_up") == 1
    assert observe(system, 1.54).session.state == TrackingState.HOLD
    returned = observe(system, 1.58)
    assert returned.session.state == TrackingState.TRACKED
    assert not pipeline.controller.pinch_dragging


def test_identical_camera_images_count_but_stale_source_and_hand_do_not():
    system = build()
    for index in range(25):
        output = observe(system, 1 + index / 30)
    assert output.metrics.camera_fps == pytest.approx(30)
    assert output.metrics.landmark_fps == pytest.approx(30)
    clock, model, pipeline, mouse, runtime = system
    moves = len(mouse.moves)
    output = runtime.poll(now=2.2)
    assert output.metrics.camera_fps == output.metrics.landmark_fps == output.metrics.cursor_fps == 0
    assert output.landmarks is None
    assert len(mouse.moves) == moves


def test_high_resolution_input_is_resized_and_coordinates_include_monitor_offset():
    system = build()
    clock, model, pipeline, mouse, runtime = system
    observe(system, 1)
    clock.now = 1.04
    model.feed(Sample(1.04, 1920, 1080, (OPEN,)))
    output = pipeline.process(np.zeros((1080, 1920, 3), np.uint8), 1.04, mouse.position())
    assert model.submissions[-1][0] == (360, 640, 3)
    x, y = output.cursor_position
    assert 100 <= x < 2020 and -50 <= y < 1030


def test_cancellation_rejects_old_motion_and_old_release_after_new_drag():
    system = build()
    old = acquire(system)
    clock, model, pipeline, mouse, runtime = system
    token = runtime.begin()
    old = replace(old, commands=(MouseCommand(CommandType.LEFT_UP),))
    pause = HandWorkerPause(runtime)
    mouse.left_down()
    pause.set()
    assert not mouse.left_pressed and runtime.begin() is None
    pause.clear()
    observe(system, 1.08)
    new = observe(system, 1.12)
    pipeline.controller.state.mouse_pressed = True
    runtime.apply(replace(new, commands=(MouseCommand(CommandType.LEFT_DOWN),)), runtime.begin())
    moves = len(mouse.moves)
    assert runtime.apply(old, token) is False
    assert mouse.left_pressed and len(mouse.moves) == moves


@pytest.mark.parametrize("age", [-0.01, 0.10])
def test_input_rejects_future_or_stale_motion_click_and_scroll_but_allows_release(age):
    system = build()
    output = acquire(system)
    clock, model, pipeline, mouse, runtime = system
    output = replace(output, observation_timestamp=clock.now - age,
                     commands=(MouseCommand(CommandType.CLICK), MouseCommand(CommandType.SCROLL, 2),
                               MouseCommand(CommandType.LEFT_DOWN), MouseCommand(CommandType.LEFT_UP)))
    runtime.apply(output, runtime.begin())
    assert not mouse.moves
    assert mouse.actions == ["left_up"]


def test_v_toggle_revokes_output_computed_before_pause():
    system = build()
    old = acquire(system)
    clock, model, pipeline, mouse, runtime = system
    baseline = json.loads(FIXTURE.read_text(encoding="utf-8"))
    v = next(Sample.from_dict(f).hands[0] for f in baseline["frames"] if f["phase"] == "pause")
    token = runtime.begin()
    for index in range(18):
        output = observe(system, 1.10 + index / 30, hand=v)
        runtime.apply(output, token)
    assert not pipeline.controller.state.enabled
    assert pipeline.generation != old.generation
    assert runtime.apply(old, token) is False
    assert not mouse.left_pressed


def test_processing_error_cancels_input_and_close_is_idempotent():
    system = build()
    old = acquire(system)
    clock, model, pipeline, mouse, runtime = system
    token = runtime.begin()
    mouse.left_down()
    runtime.fail(RuntimeError("broken model"), token)
    assert not mouse.left_pressed and not pipeline.controller.state.enabled
    assert "broken model" in runtime.error
    assert runtime.apply(old, token) is False
    runtime.close()
    runtime.close()
    pipeline.close()
    pipeline.close()
    assert model.closed_count == 1


def test_watchdog_releases_during_blocked_model_and_defers_model_close():
    class BlockingModel(Model):
        block = False

        def __init__(self):
            super().__init__()
            self.entered = threading.Event()
            self.finish = threading.Event()

        def submit(self, frame, timestamp):
            super().submit(frame, timestamp)
            if self.block:
                self.entered.set()
                assert self.finish.wait(2), "test did not release model"

    model = BlockingModel()
    system = build(model)
    acquire(system)
    clock, model, pipeline, mouse, runtime = system
    mouse.left_down()
    pipeline.controller.state.mouse_pressed = True
    model.block = True
    clock.now = 1.08
    model.feed(Sample(1.08, 640, 480, (OPEN,)))
    token = runtime.begin()
    results = []
    thread = threading.Thread(target=lambda: results.append(pipeline.process(FRAME, 1.08, mouse.position())))
    thread.start()
    try:
        assert model.entered.wait(1)
        clock.now = 1.37
        assert runtime.poll().session.state == TrackingState.LOST
        assert not mouse.left_pressed
        runtime.close()
        pipeline.close()
        assert model.closed_count == 0
        assert not pipeline.wait_closed(.01)
    finally:
        model.finish.set()
        thread.join(2)
    assert not thread.is_alive()
    assert model.closed_count == 1
    assert pipeline.wait_closed(.01)
    assert results[0].cursor_position is None and not results[0].commands
    assert runtime.apply(results[0], token) is False


def test_canceled_blocked_model_result_cannot_reacquire_new_source():
    class CancelingModel(Model):
        def submit(self, frame, timestamp):
            runtime.suspend()
            runtime.resume()

    clock, model, pipeline, mouse, runtime = system = build(CancelingModel())
    output = observe(system, 1)
    assert output.session.state == TrackingState.LOST
    assert pipeline.last_observation_at is None
    assert output.cursor_position is None and not output.commands


def test_watchdog_between_frames_preserves_selected_physical_action_sequence():
    baseline = json.loads(FIXTURE.read_text(encoding="utf-8"))
    clock, model, pipeline, mouse, runtime = system = build()
    expected = []
    for value, row in zip(baseline["frames"], baseline["expected"]):
        sample = Sample.from_dict(value)
        clock.now = sample.timestamp - 0.01
        runtime.poll()
        output = observe(system, sample.timestamp, hand=sample.hands[0] if sample.hands else None)
        runtime.apply(output, runtime.begin())
        expected.extend((a["type"], a["amount"]) if a["type"] == "scroll" else a["type"] for a in row["actions"])
    # Click/drag actions retain their order; wheel input is now fractional
    # and paced by the runtime rather than matching the old whole-notch trace.
    assert [a for a in mouse.actions if not isinstance(a, tuple)] == [a for a in expected if not isinstance(a, tuple)]
    wheel = [a[1] for a in mouse.actions if isinstance(a, tuple)]
    assert wheel and all(0 < amount <= .1 for amount in wheel)


@pytest.mark.parametrize("malformed", ["short", "nan", "edge"])
def test_invalid_hand_geometry_cannot_acquire(malformed):
    system = build()
    clock, model, pipeline, mouse, runtime = system
    points = list(OPEN.points)
    if malformed == "short":
        points.pop()
    elif malformed == "nan":
        points[0] = (float("nan"), .5, 0)
    else:
        points = [(0.001, y, z) for x, y, z in points]
    hand = HandSample(tuple(points))
    assert observe(system, 1, hand=hand).session.state == TrackingState.LOST
    assert observe(system, 1.04, hand=hand).session.state == TrackingState.LOST


def test_delayed_apply_after_loss_cannot_move_or_press():
    system = build()
    old = acquire(system)
    clock, model, pipeline, mouse, runtime = system
    token = runtime.begin()
    clock.now = 1.37
    runtime.poll()
    assert runtime.apply(replace(old, commands=(MouseCommand(CommandType.LEFT_DOWN),)), token) is False
    assert not mouse.left_pressed and not mouse.moves


def test_return_after_long_gap_starts_new_acquisition_even_without_intermediate_poll():
    system = build()
    acquire(system)
    clock, model, pipeline, mouse, runtime = system
    pipeline.controller.state.mouse_pressed = True
    mouse.left_down()
    returned = observe(system, 1.5)
    assert returned.session.state == TrackingState.HOLD
    runtime.apply(returned, runtime.begin())
    assert mouse.actions.count("left_up") == 1
    assert not pipeline.controller.pinch_dragging
    assert observe(system, 1.54).session.state == TrackingState.TRACKED


def test_each_action_rechecks_age_after_sending_motion():
    system = build()
    output = acquire(system)
    clock, model, pipeline, mouse, runtime = system

    def slow_move(*_):
        clock.now += .10
        return True

    mouse.move_to = slow_move
    runtime.apply(replace(output, commands=(MouseCommand(CommandType.CLICK),
                                           MouseCommand(CommandType.LEFT_UP))), runtime.begin())
    assert mouse.actions == ["left_up"]


def test_loss_cancels_partial_v_hold_before_hand_returns():
    system = build()
    acquire(system)
    clock, model, pipeline, mouse, runtime = system
    baseline = json.loads(FIXTURE.read_text(encoding="utf-8"))
    v = next(Sample.from_dict(f).hands[0] for f in baseline["frames"] if f["phase"] == "pause")
    for index in range(6):
        observe(system, 1.08 + index / 30, hand=v)
    assert 0 < pipeline.controller.v_progress < 1
    runtime.poll(now=1.60)
    assert pipeline.controller.v_progress == 0 and not pipeline.controller.v_waiting_for_release
    for index in range(6):
        observe(system, 1.64 + index / 30, hand=v)
    assert pipeline.controller.state.enabled
