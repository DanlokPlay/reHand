from rehand.hand.gesture_engine import GestureEngine
from rehand.hand.gestures import GestureObservation, recognize_v_gesture

from .helpers import v_hand


def test_recognizes_v_sign():
    assert recognize_v_gesture(v_hand())


def test_rejects_v_when_ring_finger_is_extended():
    hand = v_hand()
    hand.landmark[14].y = 0.48
    hand.landmark[16].y = 0.24
    assert not recognize_v_gesture(hand)


def test_rejects_v_when_index_and_middle_touch():
    hand = v_hand()
    hand.landmark[12].x = hand.landmark[8].x + 0.01
    hand.landmark[12].y = hand.landmark[8].y
    assert not recognize_v_gesture(hand)


def test_gesture_engine_rejects_one_uncertain_pinch_sample():
    engine = GestureEngine()
    assert not engine.update(GestureObservation(pinch_pressed=True), now=0.0).pinch_pressed
    assert not engine.update(GestureObservation(), now=0.04).pinch_pressed


def test_gesture_engine_confirms_sustained_pinch_at_different_frame_rates():
    for step in (1 / 30, 1 / 10):
        engine = GestureEngine()
        result = GestureObservation()
        now = 0.0
        while now <= 0.15:
            result = engine.update(GestureObservation(pinch_pressed=True), now=now)
            now += step
        assert result.pinch_pressed


def test_gesture_engine_tolerates_one_short_v_dropout():
    engine = GestureEngine()
    for now in (0.0, 0.03, 0.06, 0.09):
        result = engine.update(GestureObservation(v_sign=True), now=now)
    assert result.v_sign
    assert engine.update(GestureObservation(), now=0.12).v_sign
    assert engine.update(GestureObservation(v_sign=True), now=0.15).v_sign


def test_deep_pinch_activates_on_first_fresh_sample():
    engine = GestureEngine()
    result = engine.update(
        GestureObservation(pinch_pressed=True, pinch_deep=True, pinch_released=False),
        now=0.0,
    )
    assert result.pinch_pressed
    assert not engine.update(GestureObservation(), now=1 / 16.5).pinch_pressed


def test_recent_ready_pinch_activates_without_a_second_closed_sample():
    engine = GestureEngine()
    engine.update(GestureObservation(pinch_ready=True), now=0.0)
    result = engine.update(
        GestureObservation(pinch_pressed=True, pinch_released=False), now=0.12
    )
    assert result.pinch_pressed


def test_pinch_has_priority_over_v_and_scroll():
    engine = GestureEngine()
    result = engine.update(
        GestureObservation(
            pinch_pressed=True,
            pinch_deep=True,
            pinch_released=False,
            v_sign=True,
            scroll_direction="scroll_up",
        ),
        now=0.0,
    )
    assert result.pinch_pressed
    assert not result.v_sign
    assert result.scroll_direction is None
