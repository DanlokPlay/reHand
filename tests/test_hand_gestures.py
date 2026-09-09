from rehand.hand.gestures import GestureHistory, GestureObservation, recognize_v_gesture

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


def test_gesture_history_rejects_one_frame_pinch():
    history = GestureHistory()
    assert not history.update(GestureObservation(pinch_pressed=True), now=0.0).pinch_pressed
    assert not history.update(GestureObservation(), now=0.04).pinch_pressed


def test_gesture_history_confirms_sustained_pinch_at_different_frame_rates():
    for step in (1 / 30, 1 / 10):
        history = GestureHistory()
        result = GestureObservation()
        now = 0.0
        while now <= 0.15:
            result = history.update(GestureObservation(pinch_pressed=True), now=now)
            now += step
        assert result.pinch_pressed


def test_gesture_history_tolerates_one_short_dropout():
    history = GestureHistory()
    for now in (0.0, 0.03, 0.06, 0.09):
        result = history.update(GestureObservation(v_sign=True), now=now)
    assert result.v_sign
    assert history.update(GestureObservation(), now=0.12).v_sign
    assert history.update(GestureObservation(v_sign=True), now=0.15).v_sign
