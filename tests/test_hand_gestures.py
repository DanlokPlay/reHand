from rehand.hand.gestures import recognize_v_gesture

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
