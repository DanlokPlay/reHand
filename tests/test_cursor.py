from rehand.hand.cursor import CursorMapper, ScreenRect

from .helpers import translated, v_hand


ZONE = ((0.2, 0.1), (0.8, 0.1), (0.8, 0.9), (0.2, 0.9))


def test_cursor_mapper_maps_zone_edges_and_mirrors_x():
    mapper = CursorMapper(ScreenRect(0, 0, 1920, 1080), ZONE, inverse_x=True)
    hand = v_hand()
    current_x = (hand.landmark[0].x + hand.landmark[9].x) / 2
    left_hand = translated(hand, 0.2 - current_x)
    right_hand = translated(hand, 0.8 - current_x)
    assert mapper.map(left_hand)[0] == 1919
    assert mapper.map(right_hand)[0] == 0
