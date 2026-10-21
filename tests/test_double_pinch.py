import math
from dataclasses import replace

import pytest

from rehand.hand.controller import CommandType, PinchState
from rehand.hand.controller import HandController
from rehand.hand.gesture_engine import GestureEngine
from rehand.hand.gestures import GestureObservation, observe_gestures, pinch_metrics
from .test_pinch_pointer import apply, system
from .test_simple_pipeline import OPEN


def tap_hand(ratio, *, depth=0.0):
    points = list(OPEN.points)
    thumb = points[4]
    _, close, _, _ = pinch_metrics(OPEN.landmarks(), frame_aspect=4/3)
    # Set a known thumb/index distance while keeping the palm anchor fixed.
    horizontal = math.sqrt(max(0, (close*ratio/(4/3))**2-depth**2))
    points[8] = (thumb[0]+horizontal, thumb[1], thumb[2]+depth)
    return replace(OPEN, points=tuple(points))


@pytest.mark.parametrize('fps', [15, 30, 60])
@pytest.mark.parametrize('slowdown', [0, 80, 100])
def test_two_short_pinches_with_small_opening_click_on_first_open_sample(fps, slowdown):
    for phase_index in range(12):
        result = system(slowdown)
        _, _, pipeline, mouse, runtime = result
        anchor = mouse.position()
        try:
            phase = phase_index/(12*fps)
            previously_closed = False
            for index in range(math.ceil(.45*fps)):
                elapsed = phase+index/fps
                # The 90ms opening must be observable even with 15 FPS.
                closed = elapsed < .08 or .17 <= elapsed < .25
                output = apply(result, 1.10+elapsed, tap_hand(.5 if closed else 1.25))
                if previously_closed and not closed:
                    assert [c.type for c in output.commands] == [CommandType.CLICK]
                previously_closed = closed
            assert mouse.events == [('click', anchor), ('click', anchor)]
            assert not mouse.left_pressed and pipeline.controller.pinch_state == PinchState.OPEN
        finally:
            runtime.close()
            pipeline.close()


@pytest.mark.parametrize('fps', [30, 60])
def test_fast_confirmed_cycles_do_not_drop_alternate_clicks(fps):
    result = system()
    _, _, pipeline, mouse, runtime = result
    try:
        for index in range(10):
            output = apply(result, 1.10+index/fps, tap_hand(.5) if index % 2 == 0 else OPEN)
            assert [c.type for c in output.commands] == ([] if index % 2 == 0 else [CommandType.CLICK])
        assert len(mouse.events) == 5
        assert all(action == 'click' for action, _ in mouse.events)
    finally:
        runtime.close()
        pipeline.close()


def test_hysteresis_noise_does_not_split_a_press_or_repeat_a_click():
    result = system()
    _, _, pipeline, mouse, runtime = result
    try:
        for index, ratio in enumerate((.5, .79, .84, .89, .82, .88)):
            apply(result, 1.10+index/30, tap_hand(ratio))
            assert not mouse.events
        output = apply(result, 1.30, tap_hand(.92))
        assert [c.type for c in output.commands] == [CommandType.CLICK]
        for index in range(12):
            apply(result, 1.34+index/30, tap_hand(.82 if index % 2 else 1.30))
        assert len(mouse.events) == 1 and not mouse.left_pressed
    finally:
        runtime.close()
        pipeline.close()


def test_early_release_requires_confident_depth_and_available_fingers():
    hand = tap_hand(1.25, depth=.12)
    measured = observe_gestures(hand.landmarks(), already_pressed=True, frame_aspect=4/3)
    assert not measured.pinch_pressed and not measured.pinch_released
    points = list(tap_hand(1.25).points)
    points[4] = (.019, points[4][1], points[4][2])
    clipped = replace(OPEN, points=tuple(points))
    measured = observe_gestures(clipped.landmarks(), already_pressed=True, frame_aspect=4/3)
    assert not measured.pinch_available and not measured.pinch_released


def test_expired_uncertainty_cancels_the_tap_without_creating_an_extra_click():
    engine, controller = GestureEngine(), HandController()
    closed = GestureObservation(pinch_pressed=True, pinch_deep=True, pinch_released=False)
    uncertain = GestureObservation(pinch_released=False)
    commands = []
    for now, raw in ((1.10, closed), (1.14, uncertain), (1.18, uncertain),
                     (1.22, uncertain), (1.27, uncertain)):
        commands += controller.update(engine.update(raw, now), now=now)
    assert not commands and controller.pinch_state == PinchState.OPEN
    for now, raw in ((1.29, closed), (1.31, GestureObservation())):
        commands += controller.update(engine.update(raw, now), now=now)
    assert [c.type for c in commands] == [CommandType.CLICK]


def test_partial_opening_during_drag_keeps_previous_release_rules():
    result = system()
    _, _, pipeline, mouse, runtime = result
    pipeline.drag_release = 100
    try:
        for index in range(11):
            apply(result, 1.10+index/30, tap_hand(.5))
        assert pipeline.controller.pinch_state == PinchState.DRAGGING
        assert mouse.left_pressed
        for index in range(3):
            apply(result, 1.48+index/30, tap_hand(1.25))
            assert mouse.left_pressed and not any(action == 'click' for action, _ in mouse.events)
        for index in range(4):
            apply(result, 1.60+index/30, OPEN)
        assert [action for action, _ in mouse.events] == ['left_down', 'left_up']
        assert not mouse.left_pressed
    finally:
        runtime.close()
        pipeline.close()
