from rehand.hand.cursor import AdaptiveCursorSmoother


def test_small_alternating_detector_noise_does_not_drag_cursor_across_screen():
    smoother = AdaptiveCursorSmoother()
    smoother.reset(500, 500, 1.0)
    positions = []
    for index in range(1, 121):
        now = 1.0 + index / 60.0
        target = 500 + (8 if (index // 4) % 2 else -8)
        smoother.update(target, 500, now)
        positions.append(smoother.output_x)

    assert max(positions[20:]) - min(positions[20:]) <= 6


def test_large_motion_is_fast_but_small_stationary_adjustment_completes():
    smoother = AdaptiveCursorSmoother()
    smoother.reset(500, 500, 1.0)
    smoother.update(530, 500, 1.0 + 1 / 60)
    assert smoother.output_x >= 520

    smoother.reset(500, 500, 2.0)
    for index in range(1, 19):
        smoother.update(505, 500, 2.0 + index / 60)
    assert smoother.output_x >= 504


def test_high_slowdown_values_keep_distinct_motion_response():
    positions = []
    for scale in (.05, .01):
        smoother = AdaptiveCursorSmoother()
        smoother.reset(500, 500, 1.0)
        for index in range(1, 31):
            smoother.update(1500, 500, 1.0+index/30, movement_scale=scale)
        positions.append(smoother.output_x)
    assert positions[0] > positions[1]+100
