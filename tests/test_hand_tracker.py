from rehand.hand.tracker import (
    EdgeStabilityGate,
    StableHandSelector,
    edge_quality,
    near_physical_edge,
)

from .helpers import Handedness, translated, v_hand


ZONE = ((0.2, 0.1), (0.8, 0.1), (0.8, 0.9), (0.2, 0.9))


def test_selector_accepts_hand_across_full_physical_frame():
    selector = StableHandSelector(ZONE)
    assert selector.select([translated(v_hand(), 0.4)], [Handedness()], now=0.0) is not None


def test_selector_stays_with_nearest_hand_when_second_appears():
    selector = StableHandSelector(ZONE)
    first = translated(v_hand(), -0.12)
    second = translated(v_hand(), 0.12)
    selected = selector.select([first], [Handedness()], now=0.0)
    assert selected is not None
    selected = selector.select(
        [second, first], [Handedness(0.99, "Left"), Handedness(0.80, "Right")], now=0.1
    )
    assert selected is not None
    assert selected.handedness == "Right"


def test_selected_hand_is_retained_outside_old_zone():
    selector = StableHandSelector(ZONE)
    hand = v_hand()
    palm_x = (hand.landmark[0].x + hand.landmark[9].x) / 2
    inside = translated(hand, 0.79 - palm_x)
    just_outside = translated(hand, 0.82 - palm_x)
    assert selector.select([inside], [Handedness()], now=0.0) is not None
    assert selector.select([just_outside], [Handedness()], now=0.1) is not None


def test_new_hand_can_enter_outside_old_zone():
    selector = StableHandSelector(ZONE)
    hand = v_hand()
    palm_x = (hand.landmark[0].x + hand.landmark[9].x) / 2
    assert selector.select(
        [translated(hand, 0.82 - palm_x)], [Handedness()], now=0.0
    ) is not None


def test_selector_forgets_hand_after_memory_window():
    selector = StableHandSelector(ZONE)
    assert selector.select([v_hand()], [Handedness()], now=0.0) is not None
    assert selector.select([], [], now=0.46) is None
    assert selector.last_position is None


def test_physical_edge_uses_key_landmarks():
    hand = v_hand()
    hand.landmark[8].x = 0.01
    assert near_physical_edge(hand)


def test_fingertip_edge_does_not_mark_palm_as_unsafe():
    hand = v_hand()
    hand.landmark[8].x = 0.01
    quality = edge_quality(hand)
    assert quality.fingertips_near_edge
    assert not quality.palm_near_edge


def test_palm_support_point_at_edge_is_unsafe_for_motion():
    hand = v_hand()
    hand.landmark[9].y = 0.01
    quality = edge_quality(hand)
    assert quality.palm_near_edge


def test_edge_gate_requires_stable_return():
    gate = EdgeStabilityGate(recovery_seconds=0.12)
    assert gate.update(False, now=0.0)
    assert not gate.update(True, now=0.1)
    assert not gate.update(False, now=0.2)
    assert not gate.update(False, now=0.30)
    assert gate.update(False, now=0.32)
