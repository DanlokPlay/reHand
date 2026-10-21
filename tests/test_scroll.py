import json
from dataclasses import replace
from pathlib import Path

import pytest

from rehand.hand.controller import CommandType, HandController
from rehand.hand.gesture_engine import GestureEngine
from rehand.hand.gestures import GestureObservation, PinchAvailability, observe_gestures, pinch_availability, recognize_scroll
from rehand.virtual_mouse import VirtualMouse
from .support import HandSample
from .test_simple_pipeline import OPEN, acquire, build, observe


BASELINE = json.loads((Path(__file__).parent / 'fixtures/simple_absolute_baseline.json').read_text())
SCROLL_HAND = HandSample.from_dict(next(frame for frame in BASELINE['frames'] if frame['phase'] == 'scroll')['hands'][0])


@pytest.mark.parametrize('aspect', [1, 4/3, 16/9])
@pytest.mark.parametrize('scale', [.55, 1, 1.35])
def test_scroll_direction_follows_image_even_when_rotated_or_mirrored(aspect, scale):
    hand = replace(SCROLL_HAND, points=tuple((.5+(x-.5)*scale,.5+(y-.5)*scale,z*scale) for x,y,z in SCROLL_HAND.points))
    assert recognize_scroll(hand.landmarks(), aspect) == 'scroll_up'
    rotated = replace(hand, points=tuple((1-x,1-y,z) for x,y,z in hand.points))
    mirrored = replace(hand, points=tuple((1-x,y,z) for x,y,z in hand.points))
    assert recognize_scroll(rotated.landmarks(), aspect) == 'scroll_down'
    assert recognize_scroll(mirrored.landmarks(), aspect) == 'scroll_up'


def test_scroll_uses_its_own_visibility_and_horizontal_thumb_has_no_direction():
    points = list(SCROLL_HAND.points)
    points[4] = (points[4][0], .019, points[4][2])
    hand = replace(SCROLL_HAND, points=tuple(points)).landmarks()
    assert pinch_availability(hand) == PinchAvailability.PARTIAL
    assert observe_gestures(hand).scroll_direction == 'scroll_up'
    points[4] = (points[2][0] - .2, points[2][1], 0)
    assert recognize_scroll(replace(SCROLL_HAND, points=tuple(points)).landmarks()) is None


def feed(engine, controller, direction, now, **changes):
    measured = GestureObservation(scroll_direction=direction, **changes)
    confirmed = engine.update(measured, now)
    return confirmed, controller.update(confirmed, now=now)


def test_first_step_gap_retention_and_no_wheel_without_fresh_support():
    engine, controller = GestureEngine(), HandController()
    controller.scroll_speed = 20
    commands = []
    for index in range(5):
        _, sent = feed(engine, controller, 'scroll_up', 1+index*.033)
        commands += sent
    assert commands == [] and controller.scroll_rate == 20
    assert controller.pointer_motion_allowed
    for now in (1.165,1.198):
        confirmed, commands = feed(engine, controller, None, now)
        assert confirmed.scroll_direction == 'scroll_up'
        assert commands == []
        assert controller.scroll_rate == 0
    _, commands = feed(engine, controller, 'scroll_up', 1.23)
    assert commands == [] and controller.scroll_rate == 20
    _, commands = feed(engine, controller, 'scroll_up', 1.28)
    assert commands == [] and controller.scroll_rate == 20
    _, commands = feed(engine, controller, None, 1.44)
    assert commands == [] and controller.pointer_motion_allowed and controller.scroll_rate == 0


def test_direction_change_needs_confirmation_and_open_hand_stops_immediately():
    engine, controller = GestureEngine(), HandController()
    for now in (1,1.04,1.08,1.12):
        feed(engine, controller, 'scroll_up', now)
    for now in (1.15,1.19,1.23):
        _, commands = feed(engine, controller, 'scroll_down', now)
        assert commands == []
    _, commands = feed(engine, controller, 'scroll_down', 1.28)
    assert commands == [] and controller.scroll_rate == -5
    feed(engine, controller, None, 1.3, scroll_neutral=True)
    assert controller.pointer_motion_allowed and controller.scroll_rate == 0


def test_no_misleading_scroll_state_for_unconfirmed_four_on_four_off_pattern():
    engine, controller = GestureEngine(), HandController()
    commands, confirmed_frames = [], 0
    for index in range(60):
        observation, sent = feed(engine, controller, 'scroll_up' if index%8<4 else None, 1+index/30)
        commands += sent
        confirmed_frames += bool(observation.scroll_direction)
    assert commands == [] and confirmed_frames == 0


def test_watchdog_does_not_steal_scroll_time_and_no_catchup_burst():
    engine, controller = GestureEngine(), HandController()
    commands = []
    for index in range(60):
        now = 1+index/30
        controller.set_tracking_hold(1,'Right',now-.01)
        _, sent = feed(engine, controller, 'scroll_up', now)
        commands += sent
    assert not commands and controller.scroll_rate == 5
    _, sent = feed(engine, controller, 'scroll_up', 8)
    assert sent == [] and controller.scroll_rate == 0


def moving_system():
    clock, model, pipeline, _, runtime = build()
    mouse = VirtualMouse(pipeline.cursor_mapper.screen)
    runtime.mouse = mouse
    system = clock, model, pipeline, mouse, runtime
    runtime.apply(acquire(system), runtime.begin())
    return system


@pytest.mark.parametrize('fps', [10, 15, 30])
@pytest.mark.parametrize('direction', ['scroll_up', 'scroll_down'])
def test_cursor_keeps_moving_while_confirmed_scroll_is_applied(fps, direction):
    system = moving_system()
    _, _, pipeline, mouse, runtime = system
    hand = SCROLL_HAND if direction == 'scroll_up' else replace(
        SCROLL_HAND, points=tuple((1-x, 1-y, z) for x, y, z in SCROLL_HAND.points))
    active_positions = []
    try:
        for index in range(fps):
            moving = replace(hand, points=tuple((x+.08*index/fps, y, z) for x, y, z in hand.points))
            output = observe(system, 1.1+index/fps, hand=moving)
            assert runtime.apply(output, runtime.begin())
            if pipeline.controller.active_scroll_direction:
                assert output.cursor_position is not None
                assert mouse.position() == output.cursor_position
                active_positions.append(mouse.position())
        assert len(active_positions) >= fps-3-1
        assert abs(active_positions[-1][0]-active_positions[0][0]) > 100
        assert mouse.scroll_steps > 0 if direction == 'scroll_up' else mouse.scroll_steps < 0
    finally:
        runtime.close()
        pipeline.close()


def test_first_open_hand_after_scroll_moves_without_skipping_a_frame():
    system = moving_system()
    _, _, pipeline, mouse, runtime = system
    try:
        for index in range(10):
            output = observe(system, 1.1+index/30, hand=SCROLL_HAND)
            runtime.apply(output, runtime.begin())
        assert pipeline.controller.active_scroll_direction == 'scroll_up'
        wheel_before, position_before = mouse.scroll_steps, mouse.position()
        moved = replace(OPEN, points=tuple((x+.04, y, z) for x, y, z in OPEN.points))
        output = observe(system, 1.45, hand=moved)
        assert output.cursor_position is not None
        assert runtime.apply(output, runtime.begin())
        assert mouse.position() != position_before
        assert mouse.scroll_steps == wheel_before
        assert pipeline.controller.active_scroll_direction is None
    finally:
        runtime.close()
        pipeline.close()


def test_pinch_cancels_scroll_and_failed_input_is_reported_and_revoked():
    engine, controller = GestureEngine(), HandController()
    for now in (1,1.04,1.08,1.12):
        feed(engine,controller,'scroll_up',now)
    _, sent = feed(engine,controller,'scroll_up',1.16,pinch_pressed=True,pinch_deep=True)
    assert sent == [] and controller.pointer_motion_allowed
    system = build()
    output = acquire(system)
    clock, model, pipeline, mouse, runtime = system
    mouse.move_to = lambda *args: False
    token = runtime.begin()
    runtime.apply(output,token)
    assert runtime.error and not pipeline.controller.state.enabled
    assert not runtime.is_current(token)
