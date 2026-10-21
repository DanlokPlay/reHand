from dataclasses import replace

import pytest

from rehand.virtual_mouse import VirtualMouse
from rehand.hand.pinch_pointer import PinchPointerGuard
from rehand.hand.controller import PinchState
from rehand.hand.cursor import ScreenRect
from rehand.hand.gestures import GestureObservation
from .test_simple_pipeline import OPEN, acquire, build, observe
from .test_scroll import BASELINE
from .support import HandSample


PINCH = HandSample.from_dict(next(f for f in BASELINE['frames'] if f['phase'] == 'click')['hands'][0])


class RecordingMouse(VirtualMouse):
    def __init__(self, screen):
        super().__init__(screen)
        self.events = []

    def click(self):
        self.events.append(('click', self.position()))
        return True

    def left_down(self):
        self.events.append(('left_down', self.position()))
        return super().left_down()

    def left_up(self):
        if self.left_pressed:
            self.events.append(('left_up', self.position()))
        return super().left_up()


def system(pinch_slowdown=0):
    clock, model, pipeline, _, runtime = build()
    pipeline.pinch_pointer.pinch_slowdown = pinch_slowdown
    mouse = RecordingMouse(pipeline.cursor_mapper.screen)
    runtime.mouse = mouse
    result = clock, model, pipeline, mouse, runtime
    runtime.apply(acquire(result), runtime.begin())
    return result


def moved(hand, dx):
    return replace(hand, points=tuple((x+dx, y, z) for x, y, z in hand.points))


def apply(result, timestamp, hand):
    output = observe(result, timestamp, hand=hand)
    assert result[4].apply(output, result[4].begin())
    return output


@pytest.mark.parametrize('fps', [15, 30, 60])
@pytest.mark.parametrize('pinch_slowdown', [0, 80, 100])
def test_short_pinch_clicks_the_aimed_point_despite_palm_shift(fps, pinch_slowdown):
    result = system(pinch_slowdown)
    _, _, pipeline, mouse, runtime = result
    anchor = mouse.position()
    try:
        for index in range(round(fps*.18)):
            apply(result, 1.10+index/fps, moved(PINCH, .025+index*.001))
            assert mouse.position() == anchor
        apply(result, 1.10+round(fps*.18)/fps, moved(OPEN, .06))
        assert mouse.events == [('click', anchor)]
        assert mouse.position() == anchor
        assert not mouse.left_pressed
    finally:
        runtime.close()
        pipeline.close()


@pytest.mark.parametrize('pinch_slowdown', [0, 80, 100])
def test_drag_clicks_the_aimed_point_then_aligns_with_absolute_position(pinch_slowdown):
    result = system(pinch_slowdown)
    _, _, pipeline, mouse, runtime = result
    anchor = mouse.position()
    try:
        for index in range(11):
            apply(result, 1.10+index/30, moved(PINCH, .03+index*.002))
        assert mouse.events == [('left_down', anchor)]
        apply(result, 1.48, moved(PINCH, .06))
        for now in (1.52, 1.56, 1.60, 1.64, 1.68):
            apply(result, now, moved(PINCH, .06))
        dragged = mouse.position()
        assert dragged != anchor
        assert abs(dragged[0]-pipeline.target_position[0]) <= 2
        for now in (1.72, 1.76, 1.80):
            apply(result, now, moved(OPEN, .10))
            assert mouse.position() == dragged
        assert mouse.events == [('left_down', anchor), ('left_up', dragged)]
        assert pipeline.pinch_pointer.recovery is None
        for index in range(1, 13):
            apply(result, 1.80+index/30, moved(OPEN, .10))
        assert abs(mouse.position()[0]-pipeline.target_position[0]) <= 2
        assert abs(mouse.position()[1]-pipeline.target_position[1]) <= 2
    finally:
        runtime.close()
        pipeline.close()


def test_cancellation_of_pending_pinch_never_emits_a_click():
    result = system()
    clock, _, pipeline, mouse, runtime = result
    try:
        apply(result, 1.10, moved(PINCH, .04))
        runtime.suspend()
        assert mouse.events == []
        clock.now = 1.20
        runtime.resume()
        apply(result, 1.24, OPEN)
        apply(result, 1.28, OPEN)
        assert mouse.events == []
        assert mouse.position() == pipeline.target_position
    finally:
        runtime.close()
        pipeline.close()


def test_confirmed_drag_keeps_following_before_a_measured_release():
    guard = PinchPointerGuard(ScreenRect(0, 0, 1920, 1080))
    pressed = GestureObservation(pinch_pressed=True, pinch_released=False)
    guard.update((600, 500), (500, 500), pressed, PinchState.DRAGGING, 1)
    motion = guard.update((800, 500), (500, 500), GestureObservation(pinch_released=False),
                          PinchState.DRAGGING, 1.20)
    assert not motion.held and motion.target == (800, 500)


def test_drag_stays_in_screen_bounds_and_can_return_from_the_edge():
    guard = PinchPointerGuard(ScreenRect(-100, -50, 1920, 1080))
    pressed = GestureObservation(pinch_pressed=True, pinch_released=False)
    guard.update((600, 500), (50, 100), pressed, PinchState.DRAGGING, 1)
    edge = guard.update((-100, -50), (50, 100), pressed, PinchState.DRAGGING, 1.20)
    assert edge.target == (-100, -50)
    back = guard.update((0, 50), edge.target, pressed, PinchState.DRAGGING, 1.24)
    assert back.target == (0, 50)
