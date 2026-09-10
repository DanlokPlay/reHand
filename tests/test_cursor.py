from rehand.hand.cursor import (
    CursorMapper,
    MotionHistory,
    PalmPose,
    PalmPoseEstimator,
    RelativeCursorMapper,
    ScreenRect,
)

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


def test_relative_cursor_anchors_without_moving_then_uses_palm_scale():
    mapper = RelativeCursorMapper(
        ScreenRect(0, 0, 1000, 500), inverse_x=False, gain=0.35, deadzone_pixels=0
    )
    assert mapper.update(PalmPose(100, 100, 100), current_cursor=(500, 250)) is None
    assert mapper.update(PalmPose(150, 100, 100)) == (675, 250)


def test_relative_cursor_seeds_full_screen_from_full_camera_frame():
    mapper = RelativeCursorMapper(
        ScreenRect(100, 50, 1000, 500), inverse_x=False, gain=0.35, deadzone_pixels=0
    )

    assert mapper.seed_absolute(PalmPose(160, 180, 100), 640, 360) == (350, 300)
    assert mapper.update(PalmPose(210, 180, 100)) == (525, 300)


def test_absolute_seed_respects_mirrored_horizontal_direction():
    mapper = RelativeCursorMapper(ScreenRect(0, 0, 1000, 500), inverse_x=True)

    x, y = mapper.seed_absolute(PalmPose(64, 180, 50), 640, 360)

    assert x == 899
    assert y == 250


def test_reanchor_accepts_correction_without_moving_cursor():
    mapper = RelativeCursorMapper(
        ScreenRect(0, 0, 1000, 500), inverse_x=False, gain=0.35, deadzone_pixels=0
    )
    mapper.seed_absolute(PalmPose(320, 180, 100), 640, 360)

    mapper.reanchor(PalmPose(500, 180, 100))

    assert mapper.update(PalmPose(510, 180, 100)) == (534, 250)


def test_relative_cursor_gives_same_motion_for_proportionally_scaled_hands():
    small = RelativeCursorMapper(
        ScreenRect(0, 0, 1000, 500), inverse_x=False, gain=0.35, deadzone_pixels=0
    )
    large = RelativeCursorMapper(
        ScreenRect(0, 0, 1000, 500), inverse_x=False, gain=0.35, deadzone_pixels=0
    )
    small.update(PalmPose(100, 100, 80), current_cursor=(500, 250))
    large.update(PalmPose(200, 200, 160), current_cursor=(500, 250))
    assert small.update(PalmPose(140, 100, 80)) == large.update(
        PalmPose(280, 200, 160)
    )


def test_relative_cursor_reanchors_on_scale_jump_without_cursor_jump():
    mapper = RelativeCursorMapper(
        ScreenRect(0, 0, 1000, 500), inverse_x=False, gain=0.35, deadzone_pixels=0
    )
    mapper.update(PalmPose(100, 100, 100), current_cursor=(500, 250))
    assert mapper.update(PalmPose(180, 100, 160, reanchor_required=True)) is None
    assert mapper.update(PalmPose(196, 100, 160)) == (535, 250)


def test_relative_cursor_updates_anchor_while_clamped_at_screen_edge():
    mapper = RelativeCursorMapper(
        ScreenRect(0, 0, 1000, 500), inverse_x=False, gain=0.35, deadzone_pixels=0
    )
    mapper.update(PalmPose(100, 100, 100), current_cursor=(990, 250))
    assert mapper.update(PalmPose(180, 100, 100)) == (999, 250)
    assert mapper.update(PalmPose(170, 100, 100)) == (964, 250)


def test_palm_pose_estimator_rejects_one_landmark_scale_outlier():
    estimator = PalmPoseEstimator(scale_smoothing_seconds=0.20)
    hand = v_hand()
    first = estimator.update(hand, 1280, 720, now=0.0)
    hand.landmark[5].x += 0.20
    second = estimator.update(hand, 1280, 720, now=0.03)
    assert abs(second.scale - first.scale) / first.scale < 0.10
