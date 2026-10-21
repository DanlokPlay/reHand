from types import SimpleNamespace as NS

import numpy as np
import pytest

from rehand.hand.region import FrameRegion, HandRegionTracker
from rehand.hand.gestures import PinchAvailability, pinch_availability
from .test_simple_pipeline import OPEN


def result(points, world=None):
    return NS(hand_landmarks=[points], handedness=[[NS(category_name='Right', score=.9)]],
              hand_world_landmarks=[world] if world else [])


def test_crop_restores_physical_coordinates_and_depth_without_touching_world():
    world = [NS(x=.01, y=.02, z=.03)]*21
    raw = result([NS(x=.25, y=.75, z=-.1)]*21, world)
    restored = FrameRegion(1280, 720, 160, 80, 640, 640).restore(raw)
    point = restored.hand_landmarks[0][8]
    assert (point.x, point.y, point.z) == pytest.approx((.25, 560/720, -.05))
    assert restored.hand_world_landmarks[0] is world
    assert restored.handedness is raw.handedness


@pytest.mark.parametrize('origin', [(-100, 0), (1100, 0), (0, -100), (0, 600)])
def test_padded_crop_does_not_make_off_camera_fingers_visible(origin):
    x, y = origin
    image = FrameRegion(1280, 720, x, y, 200, 200)
    points = [NS(x=.5, y=.5, z=0.) for _ in range(21)]
    for index in (3, 4, 7, 8):
        points[index] = NS(x=.1 if x < 0 else .95 if x else .5,
                           y=.1 if y < 0 else .95 if y else .5, z=0.)
    hand = NS(landmark=image.restore(result(points)).hand_landmarks[0])
    assert pinch_availability(hand) != PinchAvailability.FULL


def test_crop_reads_original_pixels_and_pads_with_constant_black():
    tracker = HandRegionTracker()
    tracker.region = FrameRegion(1280, 720, -10, 100, 120, 120)
    tracker.size, tracker.at = (1280, 720), 1.
    source = np.zeros((720, 1280, 3), np.uint8)
    source[100:220, :110] = np.indices((120, 110))[1][..., None] % 2*255
    cropped, region = tracker.prepare(source, 1.04)
    assert cropped.shape == (120, 120, 3)
    assert not cropped[:, :10].any()
    assert np.array_equal(cropped[:, 10:], source[100:220, :110])
    assert region.left == -10


def test_first_frame_is_bounded_but_tracking_uses_source_detail():
    tracker = HandRegionTracker()
    frame = np.zeros((720, 1280, 3), np.uint8)
    working, region = tracker.prepare(frame, 1.)
    assert working.shape == (360, 640, 3)
    assert region.width == 1280
    tracker.observe(result(OPEN.landmarks().landmark), 1., 1280, 720)
    working, region = tracker.prepare(frame, 1.04)
    assert region.source_width == 1280 and region.width < 1280
    assert working.shape[1] <= 640


@pytest.mark.parametrize('reason', ['time', 'size', 'no_hand', 'reset'])
def test_loss_or_source_change_reacquires_in_full_frame(reason):
    tracker = HandRegionTracker()
    tracker.observe(result(OPEN.landmarks().landmark), 1., 640, 480)
    frame, at = np.zeros((480, 640, 3), np.uint8), 1.04
    if reason == 'time': at = 1.3
    if reason == 'size': frame = np.zeros((720, 1280, 3), np.uint8)
    if reason == 'no_hand': tracker.observe(NS(hand_landmarks=[]), 1.01, 640, 480)
    if reason == 'reset': tracker.reset()
    _, region = tracker.prepare(frame, at)
    assert (region.left, region.top) == (0, 0)
    assert (region.width, region.height) == (frame.shape[1], frame.shape[0])


def test_pipeline_keeps_source_resolution_for_a_backend_owning_its_input_crop():
    from .test_simple_pipeline import Model, build
    model = Model()
    model.owns_frame_resize = True
    clock, _, pipeline, mouse, runtime = build(model)
    try:
        clock.now = 1.
        pipeline.process(np.zeros((720, 1280, 3), np.uint8), 1., mouse.position())
        assert model.submissions[-1][0] == (720, 1280, 3)
    finally:
        runtime.close(); pipeline.close()
