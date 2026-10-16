"""Artificial landmarks and virtual events; no camera or Windows input."""
import copy
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from rehand.hand.controller import PinchState
from rehand.hand.cursor import AbsolutePalmMapper, ScreenRect
from rehand.hand.runtime import HandInputRuntime
from rehand.hand.simple_pipeline import SimpleHandPipeline
from tests.support import HandSample, Sample, SnapshotLandmarker
from .live_service import EventMouse
from .middle_double import MiddleDouble, MiddlePose, measure_middle
from .middle_pipeline import MiddlePipeline
from .smoke import open_hand

OPEN = MiddlePose(True, False, True, True)
CLOSED = MiddlePose(True, True, False, True)
AMBIGUOUS = MiddlePose(True, False, False, True)
SCREEN = ScreenRect(0, 0, 1920, 1080)


def armed_gate():
    gate = MiddleDouble()
    gate.update(OPEN, 0)
    gate.update(OPEN, .05)
    assert gate.stage == 'IDLE'
    return gate


@pytest.mark.parametrize('fps', [15, 30, 60])
def test_one_double_after_opening_with_no_repeats_even_on_long_hold(fps):
    gate = MiddleDouble()
    fires = []
    for i in range(1, 3*fps):
        t = i/fps
        pose = OPEN if t < .3 or t >= 2 else CLOSED
        update = gate.update(pose, t)
        if .4 < t < 2:
            assert update.locked and update.suppress
        if gate.take_fire():
            fires.append(t)
        assert not gate.take_fire()
    assert len(fires) == 1 and 2.04-1e-9 <= fires[0] <= 2.04+2/fps


def test_duplicate_and_reordered_measurements_cannot_confirm_close_or_release():
    gate = armed_gate()
    gate.update(CLOSED, .10)
    for t in (.10, .10, .09):
        gate.update(CLOSED, t)
    assert gate.stage == 'ARMING'
    gate.update(CLOSED, .17)
    gate.update(OPEN, .20)
    for t in (.20, .19, .20):
        gate.update(OPEN, t)
        assert not gate.take_fire()
    gate.update(OPEN, .25)
    assert gate.take_fire()
    gate.update(OPEN, .25)
    assert not gate.take_fire()


@pytest.mark.parametrize('kind', ['short', 'partial', 'invalid', 'gap', 'pause', 'cancel'])
def test_uncertain_or_cancelled_cycles_never_produce_a_click(kind):
    gate = armed_gate()
    gate.update(CLOSED, .1)
    if kind != 'short':
        gate.update(CLOSED, .17)
    if kind == 'partial':
        for i in range(1, 5):
            gate.update(AMBIGUOUS, .17+i*.07)
    elif kind == 'invalid':
        for i in range(1, 5):
            gate.update(MiddlePose(), .17+i*.07)
    elif kind == 'gap':
        gate.update(OPEN, .5)
    elif kind == 'pause':
        gate.update(OPEN, .2, enabled=False)
    elif kind == 'cancel':
        gate.cancel()
    for i in range(1, 5):
        gate.update(OPEN, .5+i*.05)
        assert not gate.take_fire()


def test_middle_never_steals_index_and_must_reopen_after_overlap():
    gate = armed_gate()
    gate.update(CLOSED, .1, index_busy=True)
    gate.update(CLOSED, .2)
    gate.update(CLOSED, .3)
    assert not gate.output.suppress and not gate.output.locked
    gate.update(OPEN, .35)
    gate.update(OPEN, .4)
    gate.update(CLOSED, .45)
    gate.update(CLOSED, .52)
    assert gate.output.locked


def test_cancelled_middle_requires_opening_and_does_not_become_index_click():
    gate = armed_gate()
    gate.update(CLOSED, .1)
    gate.cancel()
    for t in (.15, .2):
        assert gate.update(CLOSED, t).suppress
    gate.reset()
    assert not gate.output.suppress


def test_two_deliberate_cycles_create_exactly_two_double_clicks():
    gate = armed_gate()
    fires = []
    for t, pose in ((.1,CLOSED),(.17,CLOSED),(.2,OPEN),(.25,OPEN),
                    (.3,CLOSED),(.37,CLOSED),(.4,OPEN),(.45,OPEN)):
        gate.update(pose,t)
        if gate.take_fire():fires.append(t)
    assert fires == [.25,.45]


def test_one_frame_false_opening_does_not_fire_or_break_a_held_middle():
    gate = armed_gate()
    gate.update(CLOSED,.1);gate.update(CLOSED,.17)
    gate.update(OPEN,.2)
    assert not gate.take_fire()
    gate.update(CLOSED,.23)
    gate.update(OPEN,.3);gate.update(OPEN,.35)
    assert gate.take_fire()


def landmarks(closed=False, dx=0):
    result = copy.deepcopy(open_hand().landmarks)
    for index, y in ((6, .40), (7, .31), (8, .22)):
        result.landmark[index].y = y
    if closed:
        result.landmark[11] = SimpleNamespace(x=.33, y=.48, z=0)
        result.landmark[12] = SimpleNamespace(x=.29, y=.48, z=0)
    for point in result.landmark:
        point.x += dx
    return result


def test_geometry_requires_visible_chains_free_index_and_real_2d_opening():
    hand = landmarks(True)
    assert measure_middle(hand, 4/3) == CLOSED
    hand.landmark[12].z = .4
    pose = measure_middle(hand, 4/3)
    assert not pose.closed and not pose.opened
    hand.landmark[8] = copy.deepcopy(hand.landmark[4])
    assert not measure_middle(hand, 4/3).index_apart
    hand.landmark[11].x = .001
    assert not measure_middle(hand, 4/3).valid


def test_depth_change_alone_never_releases_a_confirmed_middle_pinch():
    gate = armed_gate()
    hand = landmarks(True)
    gate.update(measure_middle(hand,4/3),.1)
    gate.update(measure_middle(hand,4/3),.17)
    hand.landmark[12].z = .4
    for i in range(1,9):
        gate.update(measure_middle(hand,4/3),.17+i*.05)
        assert not gate.take_fire()
    hand = landmarks()
    hand.landmark[0].x = float('nan')
    assert not measure_middle(hand, 4/3).valid


class Feed(SnapshotLandmarker):
    def set_mode(self, mode):
        self.mode = mode
        self.packet = None


class Harness:
    def __init__(self, trial=True):
        self.now = 0.0
        self.model = Feed()
        self.mouse = EventMouse(SCREEN, clock=lambda:self.now)
        self.pipeline = MiddlePipeline(self.model, AbsolutePalmMapper(SCREEN), clock=lambda:self.now)
        self.pipeline.set_mode('trial' if trial else 'original')
        self.pipeline.reset(self.mouse.position(), now=0)
        self.runtime = HandInputRuntime(self.pipeline, self.mouse, clock=lambda:self.now)

    def feed(self, t, hand, *, captured_at=None):
        self.now = t
        hands = () if hand is None else (HandSample(tuple((p.x,p.y,p.z) for p in hand.landmark), 'Right', 1),)
        sample = Sample(t if captured_at is None else captured_at, 640, 480, hands)
        self.model.feed(sample)
        output = self.pipeline.process(sample.frame(), t, self.mouse.position())
        self.runtime.apply(output, self.runtime.epoch, now=t)
        return output

    def close(self):
        self.runtime.close()
        self.pipeline.close()


def test_real_pipeline_holds_anchor_and_emits_only_one_double_on_opening():
    h = Harness()
    try:
        for i in range(1, 7):
            h.feed(i/30, landmarks())
        anchor = h.mouse.position()
        for i in range(7, 30):
            h.feed(i/30, landmarks(True, dx=.03))
            assert h.mouse.position() == anchor
        for i in range(30, 34):
            h.feed(i/30, landmarks(False, dx=.03))
            assert h.mouse.position() == anchor
        events = h.mouse.since(0)
        assert [(e.type, e.position) for e in events] == [('double_click', anchor)]
        assert h.model.mode == 'original'
        # Return to normal pointer movement through the existing short recovery.
        for i in range(34, 43):
            h.feed(i/30, landmarks(False, dx=.06))
        assert h.mouse.position() != anchor
    finally:
        h.close()


@pytest.mark.parametrize('cause', ['loss', 'reset', 'mode', 'old_result'])
def test_pipeline_cancel_revokes_pending_middle_command(cause):
    h = Harness()
    try:
        for i in range(1, 7):h.feed(i/30, landmarks())
        for i in range(7, 12):h.feed(i/30, landmarks(True))
        assert h.pipeline.middle.output.locked
        if cause == 'loss':h.feed(.4, None)
        elif cause == 'reset':h.runtime.suspend();h.runtime.resume()
        elif cause == 'mode':h.pipeline.set_mode('original')
        elif cause == 'old_result':h.feed(.5, landmarks(), captured_at=.3)
        for i in range(18, 24):h.feed(i/30, landmarks())
        assert not h.mouse.since(0)
    finally:h.close()


def test_middle_during_an_existing_index_drag_never_steals_or_adds_a_click():
    fixture = json.loads(Path('tests/fixtures/simple_absolute_baseline.json').read_text(encoding='utf-8'))
    h = Harness()
    try:
        sample = None
        for row in fixture['frames']:
            candidate = Sample.from_dict(row)
            h.now = candidate.timestamp
            h.model.feed(candidate)
            output = h.pipeline.process(candidate.frame(),candidate.timestamp,h.mouse.position())
            h.runtime.apply(output,h.runtime.epoch,now=candidate.timestamp)
            if h.mouse.left_pressed:
                sample = candidate
                break
        assert sample is not None and h.pipeline.controller.pinch_state == PinchState.DRAGGING
        h.mouse.discard_history()
        hand = sample.hands[0].landmarks()
        hand.landmark[12] = copy.deepcopy(hand.landmark[4])
        for i in range(1,5):
            h.feed(sample.timestamp+i/30,hand)
            assert h.mouse.left_pressed
            assert not h.pipeline.middle.output.locked
        assert not h.mouse.since(0)
    finally:h.close()


def test_original_and_trial_preserve_index_reference_trace_on_all_176_frames():
    fixture = json.loads(Path('tests/fixtures/simple_absolute_baseline.json').read_text(encoding='utf-8'))
    outputs = []
    for kind, mode in ((SimpleHandPipeline, None), (MiddlePipeline, 'original'), (MiddlePipeline, 'trial')):
        model, now = Feed(), [0.0]
        screen = ScreenRect(*fixture['screen'])
        mouse = EventMouse(screen, clock=lambda:now[0])
        mouse.move_to(*fixture['initial_position'])
        pipeline = kind(model, AbsolutePalmMapper(screen), clock=lambda:now[0])
        if mode:pipeline.set_mode(mode)
        pipeline.reset(mouse.position(), now=0)
        runtime = HandInputRuntime(pipeline, mouse, clock=lambda:now[0])
        rows = []
        try:
            for row in fixture['frames']:
                sample = Sample.from_dict(row)
                now[0] = sample.timestamp
                model.feed(sample)
                output = pipeline.process(sample.frame(), sample.timestamp, mouse.position())
                runtime.apply(output, runtime.epoch, now=sample.timestamp)
                rows.append((mouse.position(), output.cursor_position, output.commands, output.session.state, output.enabled))
        finally:runtime.close();pipeline.close()
        assert len(rows) == 176
        outputs.append(rows)
    assert outputs[0] == outputs[1] == outputs[2]


def test_windows_mouse_double_keeps_both_clicks_at_one_point_without_sending_input(monkeypatch):
    import rehand.mouse as module
    gap, finish, moved = threading.Event(), threading.Event(), threading.Event()
    position, events, failures = [(600,400)], [], []
    def fake_send(flags,x=None,y=None,data=0):
        if flags == 0:position[0] = (x,y)
        events.append((flags,(x,y)))
        return True
    def fake_gap(interval):
        assert interval == .02
        gap.set()
        if not finish.wait(2):raise RuntimeError('test double click timeout')
    monkeypatch.setattr(module,'send_input_mouse',fake_send)
    monkeypatch.setattr(module.win32api,'GetCursorPos',lambda:position[0])
    monkeypatch.setattr(module,'time',SimpleNamespace(sleep=fake_gap))
    mouse = module.MouseController()
    def double():
        try:
            if not mouse.double_click():failures.append('double failed')
        except Exception as error:failures.append(str(error))
    def move():
        mouse.move_to(900,700)
        moved.set()
    double_thread, move_thread = threading.Thread(target=double), threading.Thread(target=move)
    try:
        double_thread.start()
        assert gap.wait(1)
        move_thread.start()
        assert not moved.wait(.05)
    finally:
        finish.set()
        double_thread.join(2)
        if move_thread.ident is not None:move_thread.join(2)
    assert not failures and not double_thread.is_alive() and not move_thread.is_alive()
    assert events == [(module.win32con.MOUSEEVENTF_LEFTDOWN,(600,400)),
                      (module.win32con.MOUSEEVENTF_LEFTUP,(600,400)),
                      (module.win32con.MOUSEEVENTF_LEFTDOWN,(600,400)),
                      (module.win32con.MOUSEEVENTF_LEFTUP,(600,400)),(0,(900,700))]
