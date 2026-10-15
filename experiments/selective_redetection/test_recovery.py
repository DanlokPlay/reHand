import math

import numpy as np
import pytest

from rehand.hand.controller import CommandType
from rehand.hand.gestures import GestureObservation
from experiments.selective_redetection.recovery import GuardedActions, SelectiveRecovery


@pytest.fixture
def hand():
    points = np.zeros((21, 3))
    points[:, :2] = (.5, .5)
    for i, xy in {0:(.5,.7), 5:(.4,.5), 9:(.5,.45), 13:(.58,.49), 17:(.65,.54),
                  4:(.35,.42), 8:(.4,.25)}.items():
        points[i, :2] = xy
    return points


def no_check():
    pytest.fail("ordinary motion must not invoke independent detection")


def test_whole_hand_rotation_translation_and_scale_preserve_real_motion(hand):
    guard = SelectiveRecovery()
    guard.update(hand, 1, (640,360), no_check)
    angle = .45
    rotation = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    moved = hand.copy()
    moved[:,:2] = ((hand[:,:2]*[640,360] - [320,180]) @ rotation * 1.1 + [350,160])/[640,360]
    output = guard.update(moved, 1.033, (640,360), no_check)
    assert output.palm_valid and output.fingers_valid and not output.checked
    np.testing.assert_array_equal(output.points, moved)


def test_small_position_corrections_are_not_filtered(hand):
    guard = SelectiveRecovery()
    guard.update(hand, 1, (640,360), no_check)
    moved = hand + [1/640, -1/360, 0]
    output = guard.update(moved, 1.033, (640,360), no_check)
    np.testing.assert_array_equal(output.points, moved)


def test_independent_agreement_accepts_genuine_fast_finger_change(hand):
    guard = SelectiveRecovery()
    guard.update(hand, 1, (640,360), no_check)
    moved = hand.copy()
    moved[8, 1] += .15
    result = guard.update(moved, 1.033, (640,360), lambda:moved)
    assert result.reason == "confirmed_motion" and result.fingers_valid
    np.testing.assert_array_equal(result.points, moved)


def test_false_tip_jump_is_replaced_by_independent_continuation(hand):
    guard = SelectiveRecovery()
    guard.update(hand, 1, (640,360), no_check)
    bad = hand.copy()
    bad[8, 1] += .15
    result = guard.update(bad, 1.033, (640,360), lambda:hand)
    assert result.reason == "image_correction"
    np.testing.assert_array_equal(result.points, hand)


def test_rate_limit_does_not_make_bad_fingers_reliable_or_freeze_good_palm(hand):
    guard = SelectiveRecovery()
    guard.update(hand, 1, (640,360), no_check)
    bad = hand.copy(); bad[8, 1] += .15
    guard.update(bad, 1.033, (640,360), lambda:hand)
    moved = bad + [1/640, 2/360, 0]
    result = guard.update(moved, 1.066, (640,360), no_check)
    assert result.palm_valid and not result.fingers_valid and not result.checked
    np.testing.assert_array_equal(result.points, moved)


def test_incompatible_independent_measurement_does_not_validate_new_pose(hand):
    guard = SelectiveRecovery()
    guard.update(hand, 1, (640,360), no_check)
    bad = hand.copy(); bad[8, 1] += .15
    other = hand.copy(); other[8, 0] += .15
    result = guard.update(bad, 1.033, (640,360), lambda:other)
    assert not result.fingers_valid and result.palm_valid


def test_continuous_uncertainty_cannot_reacquire_bad_geometry_by_waiting(hand):
    guard = SelectiveRecovery()
    guard.update(hand, 1, (640,360), no_check)
    bad = hand.copy(); bad[8, 1] += .15
    other = hand.copy(); other[8, 0] += .15
    for i in range(1,20):
        result = guard.update(bad, 1+i/30, (640,360), lambda:other)
        assert not result.fingers_valid
        assert result.reason != "acquired"


def test_old_stale_and_invalid_results_never_refresh_reference(hand):
    guard = SelectiveRecovery()
    guard.update(hand, 1, (640,360), no_check)
    assert guard.update(hand, 1, (640,360), no_check).reason == "old"
    assert guard.update(hand, 1.033, (640,360), no_check, completed_at=1.2).reason == "stale"
    invalid = hand.copy(); invalid[4,0] = math.nan
    output = guard.update(invalid, 1.066, (640,360), lambda:None)
    assert output.reason == "missing" and guard.reference is None


def pressed():
    return GestureObservation(pinch_pressed=True, pinch_deep=True, pinch_released=False)


def opened():
    return GestureObservation(pinch_released=True)


def dragging():
    gate = GuardedActions()
    for i in range(12):
        gate.update(pressed(), 1+i/30)
    assert gate.controller.state.mouse_pressed
    return gate


def test_one_uncertain_frame_cannot_release_a_drag():
    gate = dragging()
    assert gate.update(None, 1.4, reliable=False) == []
    assert gate.controller.state.mouse_pressed
    assert gate.update(pressed(), 1.433) == []
    assert gate.controller.state.mouse_pressed


def test_prolonged_uncertainty_cancels_without_click_and_requires_real_opening():
    gate = dragging()
    events = []
    for i in range(8):
        events.extend(gate.update(None, 1.4+i/30, reliable=False))
    assert [e.type for e in events] == [CommandType.LEFT_UP]
    for i in range(15):
        assert gate.update(pressed(), 1.7+i/30) == []
    assert not gate.controller.state.mouse_pressed
    gate.update(opened(), 2.2); gate.update(opened(), 2.233)
    events = []
    for i in range(12):
        events.extend(gate.update(pressed(), 2.266+i/30))
    assert [e.type for e in events] == [CommandType.LEFT_DOWN]


@pytest.mark.parametrize("kind", ["missing", "stale", "gap"])
def test_missing_stale_or_large_gap_cancels_drag_without_click(kind):
    gate = dragging()
    kwargs = {"present":False} if kind == "missing" else {"completed_at":1.6} if kind == "stale" else {}
    now = 2 if kind == "gap" else 1.4
    events = gate.update(pressed(), now, **kwargs)
    assert [e.type for e in events] == [CommandType.LEFT_UP]
    assert gate.rearm_required


def test_uncertainty_does_not_count_toward_new_drag_hold():
    gate = GuardedActions()
    gate.update(pressed(), 1)
    gate.update(pressed(), 1.1)
    gate.update(None, 1.2, reliable=False)
    assert gate.update(pressed(), 1.29) == []
    assert gate.update(pressed(), 1.31) == []
    assert not gate.controller.state.mouse_pressed


def test_true_opening_releases_drag_and_duplicate_frame_does_nothing():
    gate = dragging()
    assert gate.update(opened(), 1.3) == []
    events = []
    for i in range(5):
        events.extend(gate.update(opened(), 1.4+i/30))
    assert [e.type for e in events] == [CommandType.LEFT_UP]
