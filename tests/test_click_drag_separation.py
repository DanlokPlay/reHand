import math

import pytest

from rehand.hand.controller import CommandType, PinchState
from .test_double_pinch import tap_hand
from .test_pinch_pointer import apply, system
from .test_simple_pipeline import OPEN, observe


@pytest.mark.parametrize('fps', [15, 30, 60])
@pytest.mark.parametrize('opening', [.92, .95, 1.05])
@pytest.mark.parametrize('slowdown', [0, 80, 100])
def test_two_pinches_with_small_opening_click_instead_of_starting_selection(fps, opening, slowdown):
    for phase in range(12):
        result = system(slowdown)
        try:
            anchor = result[3].position()
            previous = False
            for index in range(math.ceil(.6*fps)):
                elapsed = phase/(12*fps)+index/fps
                closed = elapsed < .13 or .23 <= elapsed < .40
                output = apply(result, 1.10+elapsed, tap_hand(.5 if closed else opening))
                assert all(c.type != CommandType.LEFT_DOWN for c in output.commands)
                if previous and not closed:
                    assert [c.type for c in output.commands] == [CommandType.CLICK]
                previous = closed
            assert result[3].events == [('click', anchor), ('click', anchor)]
            assert not result[3].left_pressed
        finally:
            result[4].close()
            result[2].close()


def test_even_smaller_openings_cannot_accumulate_a_drag_across_pinches():
    result = system()
    try:
        for index in range(22):
            elapsed = index/30
            closed = elapsed < .13 or .23 <= elapsed < .40
            apply(result, 1.10+elapsed, tap_hand(.5 if closed else .85))
            assert not result[3].left_pressed
            assert not result[3].events
        apply(result, 1.86, OPEN)
        assert [action for action, _ in result[3].events] == ['click']
    finally:
        result[4].close()
        result[2].close()


@pytest.mark.parametrize('uncertain_depth', [False, True])
def test_relaxation_near_the_hold_deadline_requires_a_new_continuous_hold(uncertain_depth):
    result = system()
    try:
        for index in range(9):
            apply(result, 1.10+index/30, tap_hand(.5))
        relaxed = tap_hand(1.25, depth=.12) if uncertain_depth else tap_hand(.85)
        for now in (1.383, 1.416):
            apply(result, now, relaxed)
            assert not result[3].left_pressed
        for now in (1.45, 1.50, 1.55, 1.60, 1.65, 1.70, 1.74):
            apply(result, now, tap_hand(.5))
            assert not result[3].left_pressed
        apply(result, 1.76, tap_hand(.5))
        assert [action for action, _ in result[3].events] == ['left_down']
        assert result[2].controller.pinch_state == PinchState.DRAGGING
    finally:
        result[4].close()
        result[2].close()


def test_unobserved_interval_cannot_complete_the_hold_timer():
    result = system()
    try:
        for now in (1.10, 1.15, 1.20, 1.43, 1.48, 1.53, 1.58, 1.63, 1.68, 1.72):
            apply(result, now, tap_hand(.5))
            assert not result[3].left_pressed
        apply(result, 1.74, tap_hand(.5))
        assert [action for action, _ in result[3].events] == ['left_down']
    finally:
        result[4].close()
        result[2].close()


@pytest.mark.parametrize('fps, latency', [(15, .035), (30, .065), (30, .035), (60, .035)])
def test_intentional_hold_still_starts_drag_with_realistic_result_intervals(fps, latency):
    result = system()
    try:
        next_frame = 1.10
        first_down = None
        for index in range(80):
            now = 1.10+latency+index*.01
            if now >= next_frame+latency-1e-9:
                output = observe(result, now, hand=tap_hand(.74), packet_time=next_frame)
                result[4].apply(output, result[4].begin())
                if first_down is None and any(c.type == CommandType.LEFT_DOWN for c in output.commands):
                    first_down = next_frame-1.10
                next_frame += 1/fps
            else:
                result[0].now = now
                result[4].poll()
        assert first_down is not None and .30-1e-9 <= first_down <= .30+2/fps
        assert [action for action, _ in result[3].events] == ['left_down']
    finally:
        result[4].close()
        result[2].close()


@pytest.mark.parametrize('fps, latency', [(15, .035), (30, .065), (30, .035), (60, .035)])
def test_small_opening_double_pinch_works_with_latency_and_palm_motion(fps, latency):
    from .test_pinch_pointer import moved
    result = system()
    try:
        next_frame = 1.10
        for index in range(85):
            now = 1.10+latency+index*.01
            if now >= next_frame+latency-1e-9:
                elapsed = next_frame-1.10
                ratio = .5 if elapsed < .13 else .74 if .23 <= elapsed < .40 else .95
                hand = moved(tap_hand(ratio), 0 if elapsed < .13 else .005)
                output = observe(result, now, hand=hand, packet_time=next_frame)
                assert all(c.type != CommandType.LEFT_DOWN for c in output.commands)
                assert result[4].apply(output, result[4].begin())
                next_frame += 1/fps
            else:
                result[0].now = now
                result[4].poll()
        clicks = result[3].events
        assert len(clicks) == 2 and clicks[0][0] == clicks[1][0] == 'click'
        assert clicks[0][1] == clicks[1][1]
    finally:
        result[4].close()
        result[2].close()
