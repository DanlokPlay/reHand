import math
from types import SimpleNamespace

import pytest

from rehand.hand.gesture_space import spatial_hand
from rehand.hand.gestures import observe_gestures
from .helpers import v_hand
from .test_double_pinch import tap_hand
from .test_landmarker import bare_adapter, result
from .test_scroll import SCROLL_HAND
from .test_simple_pipeline import build, FRAME
from rehand.hand.landmarker import LandmarkPacket, LandmarkedHand
from .test_pinch_pointer import RecordingMouse


def rotated(points, yaw=0, roll=0, scale=1, aspect=4/3):
    yaw, roll = math.radians(yaw), math.radians(roll)
    worlds, image = [], []
    for p in points:
        x, y, z = (p.x-.5)*aspect, p.y-.5, p.z*aspect
        x, z = x*math.cos(yaw)+z*math.sin(yaw), -x*math.sin(yaw)+z*math.cos(yaw)
        x, y = x*math.cos(roll)-y*math.sin(roll), x*math.sin(roll)+y*math.cos(roll)
        worlds.append(SimpleNamespace(x=x*.2*scale, y=y*.2*scale, z=z*.2*scale))
        image.append(SimpleNamespace(x=.5+x*.6/aspect, y=.5+y*.6, z=z*.6/aspect))
    return SimpleNamespace(landmark=image), SimpleNamespace(landmark=worlds)


@pytest.mark.parametrize('yaw', [0, 30, 60, 75, -75])
@pytest.mark.parametrize('roll', [0, 35, -60])
@pytest.mark.parametrize('scale', [.5, 1, 2])
def test_pinch_and_v_shapes_survive_sideways_rotations(yaw, roll, scale):
    for ratio, pressed in ((.5, True), (1.25, False)):
        image, world = rotated(tap_hand(ratio).landmarks().landmark, yaw, roll, scale)
        observation = observe_gestures(image, frame_aspect=4/3, already_pressed=not pressed,
                                       world_landmarks=world)
        assert observation.pinch_pressed == pressed
        if not pressed:
            assert observation.pinch_released
    image, world = rotated(v_hand().landmark, yaw, roll, scale)
    assert observe_gestures(image, frame_aspect=4/3, world_landmarks=world).v_sign


def test_separated_fingertips_overlapping_in_projection_do_not_press():
    image, world = rotated(tap_hand(2).landmarks().landmark, 90)
    assert abs(image.landmark[4].x-image.landmark[8].x) < 1e-6
    assert not observe_gestures(image, frame_aspect=4/3, world_landmarks=world).pinch_pressed


@pytest.mark.parametrize('bad', [None, [], [SimpleNamespace(x=0, y=0, z=0)]*21,
                               [SimpleNamespace(x=float('nan'), y=0, z=0)]*21])
def test_missing_or_degenerate_world_uses_existing_image_geometry(bad):
    image = tap_hand(.5).landmarks()
    world = SimpleNamespace(landmark=bad) if bad is not None else None
    assert spatial_hand(world) is None
    assert observe_gestures(image, frame_aspect=4/3, world_landmarks=world) == observe_gestures(image, frame_aspect=4/3)


def test_world_landmarks_are_kept_in_the_same_result_packet():
    adapter = bare_adapter()
    adapter._pending[1000] = 1.0
    adapter._pending_order.append(1000)
    raw = result()
    _, world = rotated(v_hand().landmark, 60)
    raw.hand_world_landmarks = [world.landmark]
    adapter._on_result(raw, None, 1000)
    hand = adapter.latest().hands[0]
    assert hand.world_landmarks.landmark == world.landmark
    assert hand.landmarks.landmark == raw.hand_landmarks[0]


@pytest.mark.parametrize('yaw', [0, 30, 60, 75, -75])
def test_sideways_thumb_keeps_scroll_direction_when_it_points_up(yaw):
    image, world = rotated(SCROLL_HAND.landmarks().landmark, yaw)
    assert observe_gestures(image, frame_aspect=4/3, world_landmarks=world).scroll_direction == 'scroll_up'


@pytest.mark.parametrize('yaw', [0, 60, 75])
def test_pipeline_world_geometry_keeps_two_taps_separate_from_a_drag(yaw):
    clock, model, pipeline, _, runtime = build()
    mouse = RecordingMouse(pipeline.cursor_mapper.screen)
    runtime.mouse = mouse
    def feed(now, ratio):
        image, world = rotated(tap_hand(ratio).landmarks().landmark, yaw)
        clock.now = now
        model.packet = LandmarkPacket(now, round(now*1000), (LandmarkedHand(image,
                                      SimpleNamespace(classification=[]), 1, world),))
        output = pipeline.process(FRAME, now, mouse.position())
        runtime.apply(output, runtime.begin())
    try:
        for t in (1, 1.04, 1.08):
            feed(t, 1.25)
        for t, ratio in ((1.12, .5), (1.16, .5), (1.20, 1.25),
                         (1.25, .5), (1.29, .5), (1.33, 1.25)):
            feed(t, ratio)
        assert [event[0] for event in mouse.events] == ['click', 'click']
        for i in range(12):
            feed(1.5+i/30, .5)
        assert mouse.left_pressed
        for t in (1.92, 1.96, 2.0):
            feed(t, 1.25)
        assert not mouse.left_pressed
        assert [event[0] for event in mouse.events] == ['click', 'click', 'left_down', 'left_up']
    finally:
        runtime.close()
        pipeline.close()
