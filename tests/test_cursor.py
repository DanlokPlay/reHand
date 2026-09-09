from rehand.hand.cursor import CursorMapper, MotionHistory, ScreenRect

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


def test_cursor_mapper_maps_filtered_points_strictly():
    mapper = CursorMapper(ScreenRect(0, 0, 1001, 501), ZONE, inverse_x=False)
    assert mapper.map_point(0.2, 0.1) == (0, 0)
    assert mapper.map_point(0.8, 0.9) == (1000, 500)


def test_motion_history_rejects_single_coordinate_spike():
    history = MotionHistory()
    history.update(0.5, 0.5, now=0.0)
    history.update(0.5, 0.5, now=0.05)
    x, y = history.update(0.95, 0.05, now=0.10)
    assert abs(x - 0.5) < 0.01
    assert abs(y - 0.5) < 0.01


def test_motion_history_follows_sustained_movement():
    history = MotionHistory()
    result = (0.0, 0.0)
    for index, value in enumerate((0.30, 0.40, 0.50, 0.60, 0.70, 0.80)):
        result = history.update(value, 0.5, now=index * 0.04)
    assert result[0] > 0.55
    assert result[1] == 0.5
