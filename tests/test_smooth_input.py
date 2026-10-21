import math
from dataclasses import replace

import pytest

from rehand.hand.controller import PinchState
from rehand.hand.cursor import ScreenRect
from rehand.hand.gestures import GestureObservation
from rehand.hand.pinch_pointer import PinchPointerGuard
from rehand.virtual_mouse import VirtualMouse
from .test_pinch_pointer import PINCH, apply, system
from .test_scroll import SCROLL_HAND
from .test_simple_pipeline import FRAME, OPEN, acquire, build, observe
from .support import Sample


class WheelMouse(VirtualMouse):
    def __init__(self, screen, clock):
        super().__init__(screen)
        self.clock = clock
        self.wheel = []

    def scroll(self, steps):
        self.wheel.append((self.clock.now, steps))
        return super().scroll(steps)


def wheel_system(speed=5):
    clock, model, pipeline, _, runtime = build()
    mouse = WheelMouse(pipeline.cursor_mapper.screen, clock)
    runtime.mouse = mouse
    pipeline.controller.scroll_speed = speed
    result = clock, model, pipeline, mouse, runtime
    runtime.apply(acquire(result), runtime.begin())
    return result


def pump(result, fps, *, start=1.10, duration=2, hand=SCROLL_HAND):
    clock, _, _, _, runtime = result
    frames = {round(start+i/fps, 9) for i in range(round(duration*fps)+1)}
    polls = {round(start+i/100, 9) for i in range(round(duration*100)+1)}
    for now in sorted(frames | polls):
        clock.now = now
        if now in frames:
            output = observe(result, now, hand=hand)
            assert runtime.apply(output, runtime.begin())
        if now in polls:
            runtime.poll()


@pytest.mark.parametrize('fps', [15, 30, 60])
@pytest.mark.parametrize('speed', [1, 5, 20])
@pytest.mark.parametrize('sign', [-1, 1])
def test_wheel_is_frequent_fractional_and_keeps_total_speed(fps, speed, sign):
    result = wheel_system(speed)
    _, _, pipeline, mouse, runtime = result
    hand = SCROLL_HAND if sign == 1 else replace(
        SCROLL_HAND, points=tuple((1-x, 1-y, z) for x, y, z in SCROLL_HAND.points))
    try:
        pump(result, fps, duration=2, hand=hand)
        steady = [(now, steps) for now, steps in mouse.wheel if 1.70 < now <= 2.70]
        assert len(steady) >= 80
        assert sum(steps for _, steps in steady) == pytest.approx(sign*speed, abs=1/120+1e-6)
        assert all(0 < sign*steps <= speed*.020+1/120 for _, steps in steady)
        assert max(second[0]-first[0] for first, second in zip(steady, steady[1:])) <= .020001
    finally:
        runtime.close()
        pipeline.close()


@pytest.mark.parametrize('stop', ['open', 'pinch', 'pause', 'missing'])
def test_smooth_wheel_stops_without_a_queue_or_late_burst(stop):
    result = wheel_system()
    clock, _, pipeline, mouse, runtime = result
    try:
        pump(result, 30, duration=.60)
        assert mouse.wheel
        if stop == 'pause':
            runtime.suspend()
        else:
            output = observe(result, 1.72, hand=OPEN if stop == 'open' else PINCH if stop == 'pinch' else None)
            runtime.apply(output, runtime.begin())
        before = len(mouse.wheel)
        for now in (1.73, 1.76, 1.9, 4.0):
            clock.now = now
            runtime.poll()
        assert len(mouse.wheel) == before
        if stop == 'pause':
            runtime.resume()
        pump(result, 30, start=4.1, duration=.4)
        assert len(mouse.wheel) > before
        assert all(abs(steps) <= .101 for _, steps in mouse.wheel[before:])
    finally:
        runtime.close()
        pipeline.close()


def test_smooth_wheel_failure_revokes_input():
    result = wheel_system()
    clock, _, pipeline, mouse, runtime = result
    try:
        pump(result, 30, duration=.3)
        token = runtime.begin()
        mouse.scroll = lambda steps: False
        clock.now = 1.41
        runtime.poll()
        assert runtime.error and not pipeline.controller.state.enabled
        assert not runtime.is_current(token)
    finally:
        runtime.close()
        pipeline.close()


def test_system_adapter_preserves_small_wheel_deltas(monkeypatch):
    import rehand.mouse as module
    received = []
    monkeypatch.setattr(module, 'send_input_mouse', lambda flags, **kwargs: received.append(kwargs['data']) or True)
    mouse = module.MouseController()
    monkeypatch.setattr(mouse, 'position', lambda: (500, 500))
    for steps in (1/120, -1/120, .05, -.05):
        assert mouse.scroll(steps)
    assert received == [1, -1, 6, -6]


def test_live_poll_rechecks_scroll_freshness_after_a_delayed_cursor_move():
    result = wheel_system()
    clock, model, pipeline, mouse, runtime = result
    try:
        pump(result, 30, duration=.3)
        clock.now = 1.41
        model.packet = None
        pipeline.process(FRAME, 1.41, mouse.position())
        hand = replace(SCROLL_HAND, points=tuple((x+.04, y, z) for x, y, z in SCROLL_HAND.points))
        model.feed(Sample(1.41, 640, 480, (hand,)))
        before = len(mouse.wheel)
        original = mouse.move_to
        def delayed_move(x, y):
            clock.now += .1
            return original(x, y)
        mouse.move_to = delayed_move
        runtime.poll()
        assert len(mouse.wheel) == before
    finally:
        runtime.close()
        pipeline.close()


@pytest.mark.parametrize('fps', [15, 30, 60])
@pytest.mark.parametrize('slowdown', [0, 80, 100])
def test_long_drag_tracks_absolute_position_without_accumulating_offset(fps, slowdown):
    result = system(slowdown)
    _, _, pipeline, mouse, runtime = result
    try:
        errors = []
        for index in range(8*fps):
            elapsed = index/fps
            dx = .02*math.sin(elapsed*2)
            dy = .015*math.sin(elapsed*1.7)
            hand = replace(PINCH, points=tuple((x+dx, y+dy, z) for x, y, z in PINCH.points))
            apply(result, 1.10+elapsed, hand)
            if elapsed >= 1:
                assert pipeline.controller.pinch_state == PinchState.DRAGGING
                errors.append(math.dist(mouse.position(), pipeline.target_position))
        assert max(errors) <= 12
        for index in range(1, fps+1):
            apply(result, 9.10+index/fps, hand)
        assert math.dist(mouse.position(), pipeline.target_position) <= 2
        dropped = mouse.position()
        for index in range(1, fps+1):
            apply(result, 10.10+index/fps, OPEN)
            if not mouse.left_pressed:
                break
        assert mouse.events[-1] == ('left_up', dropped)
        assert pipeline.pinch_pointer.recovery is None
    finally:
        runtime.close()
        pipeline.close()


def test_drag_edges_do_not_change_the_mapping_on_repeated_round_trips():
    guard = PinchPointerGuard(ScreenRect(0, 0, 1920, 1080))
    pressed = GestureObservation(pinch_pressed=True, pinch_released=False)
    guard.update((700, 600), (500, 500), pressed, PinchState.DRAGGING, 1)
    cursor = (500, 500)
    for index in range(60):
        target = ((0, 0), (1919, 1079), (700, 600))[index % 3]
        motion = guard.update(target, cursor, pressed, PinchState.DRAGGING, 1.2+index*.04)
        assert motion.target == target
        cursor = motion.target


def test_uncertain_first_drag_sample_does_not_restore_a_click_offset_after_drop():
    guard = PinchPointerGuard(ScreenRect(0, 0, 1920, 1080))
    guard.update((600, 500), (500, 500), GestureObservation(pinch_pressed=True), PinchState.PENDING, 1)
    uncertain = GestureObservation(pinch_released=False)
    first = guard.update((650, 500), (500, 500), uncertain, PinchState.DRAGGING, 1.31)
    assert first.held and first.target == (500, 500)
    guard.update((680, 500), first.target, uncertain, PinchState.RELEASING, 1.4)
    dropped = guard.update((700, 500), first.target, GestureObservation(), PinchState.OPEN, 1.5)
    assert dropped.target == first.target and guard.recovery is None
