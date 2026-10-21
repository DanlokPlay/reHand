import math

import pytest

from rehand.hand.controller import PinchState
from rehand.hand.cursor import AdaptiveCursorSmoother, ScreenRect
from rehand.hand.gesture_engine import GestureEngine
from rehand.hand.gestures import GestureObservation
from rehand.hand.pinch_pointer import PinchPointerGuard
from .test_double_pinch import tap_hand
from .test_pinch_pointer import apply, moved, system
from .test_simple_pipeline import OPEN, observe


@pytest.mark.parametrize('fps', [15, 30, 60])
@pytest.mark.parametrize('ratio', [.65, .74])
def test_short_non_deep_pinches_do_not_depend_on_camera_phase(fps, ratio):
    for phase in range(12):
        result = system()
        try:
            for index in range(math.ceil(.45*fps)):
                elapsed = phase/(12*fps)+index/fps
                closed = elapsed < .08 or .17 <= elapsed < .25
                apply(result, 1.10+elapsed, tap_hand(ratio if closed else 1.25))
            clicks = [position for action, position in result[3].events if action == 'click']
            assert len(clicks) == 2, (fps, ratio, phase, clicks)
        finally:
            result[4].close()
            result[2].close()


def test_first_non_deep_pinch_after_long_aiming_needs_no_extra_frame():
    result = system()
    try:
        for index in range(31):
            apply(result, 1.10+index/30, OPEN)
        apply(result, 2.14, tap_hand(.74))
        assert result[2].controller.pinch_state == PinchState.PENDING
        apply(result, 2.18, tap_hand(1.25))
        assert len(result[3].events) == 1
    finally:
        result[4].close()
        result[2].close()


@pytest.mark.parametrize('interruption', ['gap', 'unavailable'])
def test_untrusted_interruption_revokes_open_preparation(interruption):
    engine = GestureEngine()
    engine.update(GestureObservation(), 1)
    if interruption == 'unavailable':
        engine.update(GestureObservation(pinch_available=False, pinch_released=False), 1.04)
    closed = GestureObservation(pinch_pressed=True, pinch_released=False)
    result = engine.update(closed, 1.25 if interruption == 'gap' else 1.08)
    assert not result.pinch_pressed


def test_confirmed_drag_keeps_moving_in_the_intermediate_finger_band():
    guard = PinchPointerGuard(ScreenRect(0, 0, 1920, 1080))
    closed = GestureObservation(pinch_pressed=True, pinch_released=False)
    guard.update((500, 500), (500, 500), closed, PinchState.DRAGGING, 1)
    motion = guard.update((550, 500), (500, 500), GestureObservation(pinch_released=False),
                          PinchState.DRAGGING, 1.24)
    assert not motion.held and motion.target == (550, 500)


@pytest.mark.parametrize('reason', ['released', 'unavailable'])
def test_drag_still_holds_the_drop_position_when_open_or_unavailable(reason):
    guard = PinchPointerGuard(ScreenRect(0, 0, 1920, 1080))
    closed = GestureObservation(pinch_pressed=True, pinch_released=False)
    guard.update((500, 500), (500, 500), closed, PinchState.DRAGGING, 1)
    measured = GestureObservation() if reason == 'released' else GestureObservation(
        pinch_available=False, pinch_released=False)
    motion = guard.update((550, 500), (500, 500), measured, PinchState.DRAGGING, 1.24)
    assert motion.held and motion.target == (500, 500)


@pytest.mark.parametrize('fps', [15, 30, 60])
@pytest.mark.parametrize('speed', [15, 30, 60])
def test_precision_filter_has_no_slow_motion_deadzone(fps, speed):
    smoother = AdaptiveCursorSmoother()
    smoother.reset(500, 500, now=1)
    errors = []
    for index in range(1, fps*3+1):
        target = 500+round(speed*index/fps)
        smoother.update(target, 500, now=1+index/fps, precise=True)
        errors.append(abs(target-smoother.output_x))
    assert max(errors) <= 2


@pytest.mark.parametrize('fps', [15, 30, 60])
@pytest.mark.parametrize('slowdown', [0, 80, 100])
def test_drag_moves_continuously_when_fingers_repeatedly_relax(fps, slowdown):
    result = system(slowdown)
    result[2].drag_release = 100
    try:
        for index in range(math.ceil(.6*fps)):
            apply(result, 1.10+index/fps, tap_hand(.5))
        assert result[3].left_pressed
        errors = []
        for index in range(fps*3):
            ratio = 1.25 if index % 3 == 1 else .5
            hand = moved(tap_hand(ratio), .008*index/fps)
            apply(result, 1.75+index/fps, hand)
            assert result[2].controller.pinch_state == PinchState.DRAGGING
            errors.append(math.dist(result[3].position(), result[2].target_position))
        assert max(errors) <= 2
        dropped = result[3].position()
        for index in range(1, fps+1):
            apply(result, 4.75+index/fps, OPEN)
            if not result[3].left_pressed:
                break
        assert result[3].events[-1] == ('left_up', dropped)
    finally:
        result[4].close()
        result[2].close()


@pytest.mark.parametrize('fps', [15, 30, 60])
def test_relaxed_drag_stays_held_until_an_actual_full_opening(fps):
    result = system()
    result[2].drag_release = 100
    try:
        for index in range(math.ceil(.6*fps)):
            apply(result, 1.10+index/fps, tap_hand(.5))
        for index in range(fps*2):
            apply(result, 1.75+index/fps, moved(tap_hand(1.25), .008*index/fps))
            assert result[2].controller.pinch_state == PinchState.DRAGGING
            assert result[3].left_pressed
            assert math.dist(result[3].position(), result[2].target_position) <= 2
        dropped = result[3].position()
        for index in range(fps):
            apply(result, 3.80+index/fps, OPEN)
            if not result[3].left_pressed:
                break
        assert result[3].events[-1] == ('left_up', dropped)
    finally:
        result[4].close()
        result[2].close()


def two_taps(dx, *, excursion=False, delay=0):
    result = system()
    try:
        for index in range(15+round(delay*30)):
            elapsed = index/30
            if index < 2:
                hand = tap_hand(.5)
            elif .23+delay <= elapsed < .30+delay:
                hand = moved(tap_hand(.5), dx)
            else:
                hand = moved(OPEN, .025 if excursion and index == 3 else dx)
            apply(result, 1.10+elapsed, hand)
        return [position for action, position in result[3].events if action == 'click']
    finally:
        result[4].close()
        result[2].close()


def test_two_nearby_taps_share_one_click_position():
    clicks = two_taps(.005)
    assert len(clicks) == 2 and clicks[0] == clicks[1]


@pytest.mark.parametrize('case', ['far', 'leave_and_return', 'timeout'])
def test_click_pair_cancels_when_user_leaves_or_waits(case):
    clicks = two_taps(.02 if case == 'far' else .005,
                      excursion=case == 'leave_and_return', delay=.7 if case == 'timeout' else 0)
    assert len(clicks) == 2 and clicks[0] != clicks[1]


def test_drag_after_a_click_uses_its_own_aim_point():
    result = system()
    try:
        apply(result, 1.10, tap_hand(.5))
        apply(result, 1.14, OPEN)
        first = result[3].position()
        for index in range(1, 5):
            apply(result, 1.14+index/30, moved(OPEN, .004))
        aim = result[3].position()
        assert 0 < math.dist(first, aim) < 24
        for index in range(11):
            apply(result, 1.30+index/30, moved(tap_hand(.5), .004))
        assert result[3].events == [('click', first), ('left_down', aim)]
    finally:
        result[4].close()
        result[2].close()


def test_tracking_gap_revokes_click_pair_after_the_normal_frame_budget():
    result = system()
    try:
        apply(result, 1.10, tap_hand(.5))
        apply(result, 1.14, OPEN)
        result[0].now = 1.25
        result[4].poll()
        assert result[2].pinch_pointer.click_position is not None
        result[0].now = 1.33
        result[4].poll()
        assert result[2].pinch_pointer.click_position is None
    finally:
        result[4].close()
        result[2].close()


def test_a_new_result_without_a_hand_revokes_pair_immediately():
    result = system()
    try:
        apply(result, 1.10, tap_hand(.5))
        apply(result, 1.14, OPEN)
        apply(result, 1.18, None)
        assert result[2].pinch_pointer.click_position is None
    finally:
        result[4].close()
        result[2].close()


@pytest.mark.parametrize('fps, latency', [(15, .035), (30, .065), (30, .035), (60, .035)])
def test_click_pair_works_with_delayed_results_and_polling_between_frames(fps, latency):
    result = system()
    try:
        next_frame = 1.10
        for index in range(80):
            now = 1.10+latency+index*.01
            if now >= next_frame+latency-1e-9:
                elapsed = next_frame-1.10
                hand = (tap_hand(.5) if elapsed < .08 else moved(tap_hand(.5), .005)
                        if .23 <= elapsed < .31 else moved(OPEN, .005))
                output = observe(result, now, hand=hand, packet_time=next_frame)
                assert result[4].apply(output, result[4].begin())
                next_frame += 1/fps
            else:
                result[0].now = now
                result[4].poll()
        clicks = [position for action, position in result[3].events if action == 'click']
        assert len(clicks) == 2 and clicks[0] == clicks[1]
    finally:
        result[4].close()
        result[2].close()


@pytest.mark.parametrize('reason', ['scroll', 'v', 'unavailable', 'reset', 'cursor_excursion'])
def test_interruption_does_not_snap_the_next_click_to_an_old_target(reason):
    guard = PinchPointerGuard(ScreenRect(0, 0, 1920, 1080))
    closed = GestureObservation(pinch_pressed=True, pinch_released=False)
    opened = GestureObservation()
    guard.update((500, 500), (500, 500), closed, PinchState.PENDING, 1)
    guard.update((500, 500), (500, 500), opened, PinchState.OPEN, 1.04, clicked=True)
    if reason == 'reset':
        guard.reset()
    else:
        measured = (GestureObservation(scroll_direction='scroll_up') if reason == 'scroll' else
                    GestureObservation(v_sign=True) if reason == 'v' else
                    GestureObservation(pinch_available=False, pinch_released=False)
                    if reason == 'unavailable' else opened)
        guard.update((500, 500), (526, 500) if reason == 'cursor_excursion' else (500, 500),
                     measured, PinchState.OPEN, 1.08)
    guard.update((510, 500), (510, 500), closed, PinchState.PENDING, 1.12)
    motion = guard.update((510, 500), (510, 500), opened, PinchState.OPEN, 1.16, clicked=True)
    assert motion.target == (510, 500)


@pytest.mark.parametrize('window, expected', [(.10, (510, 500)), (.80, (500, 500))])
def test_pair_respects_the_configured_system_double_click_time(window, expected):
    guard = PinchPointerGuard(ScreenRect(0, 0, 1920, 1080))
    guard.double_click_seconds = window
    closed, opened = GestureObservation(pinch_pressed=True, pinch_released=False), GestureObservation()
    guard.update((500, 500), (500, 500), closed, PinchState.PENDING, 1)
    guard.update((500, 500), (500, 500), opened, PinchState.OPEN, 1.04, clicked=True)
    guard.update((510, 500), (510, 500), closed, PinchState.PENDING, 1.30)
    motion = guard.update((510, 500), (510, 500), opened, PinchState.OPEN, 1.34, clicked=True)
    assert motion.target == expected


def test_native_adapter_and_runtime_read_the_double_click_time_without_changing_it(monkeypatch):
    import rehand.mouse as module
    from rehand.hand.runtime import HandInputRuntime
    monkeypatch.setattr(module.user32, 'GetDoubleClickTime', lambda: 650)
    result = system()
    try:
        native_mouse = module.MouseController()
        assert native_mouse.double_click_seconds == .65
        runtime = HandInputRuntime(result[2], native_mouse, clock=result[0])
        assert runtime.pipeline.pinch_pointer.double_click_seconds == .65
    finally:
        result[4].close()
        result[2].close()


@pytest.mark.parametrize('stale_after_move', [False, True])
def test_a_discarded_click_cannot_prepare_a_later_pair(stale_after_move):
    result = system()
    clock, _, pipeline, mouse, runtime = result
    try:
        apply(result, 1.10, tap_hand(.5))
        output = observe(result, 1.14, hand=OPEN)
        if stale_after_move:
            original = mouse.move_to
            def delayed(x, y):
                clock.now += .1
                return original(x, y)
            mouse.move_to = delayed
        else:
            clock.now = 1.24
        assert runtime.apply(output, runtime.begin())
        assert not mouse.events
        assert pipeline.pinch_pointer.click_position is None
    finally:
        runtime.close()
        pipeline.close()
