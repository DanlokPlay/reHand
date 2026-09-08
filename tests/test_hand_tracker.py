from rehand.hand.tracker import StableHandSelector

from .helpers import Handedness, translated, v_hand


ZONE = ((0.2, 0.1), (0.8, 0.1), (0.8, 0.9), (0.2, 0.9))


def test_selector_rejects_hand_outside_work_zone():
    selector = StableHandSelector(ZONE)
    assert selector.select([translated(v_hand(), 0.5)], [Handedness()], now=0.0) is None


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
