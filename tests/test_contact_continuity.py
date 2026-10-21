from dataclasses import replace
from types import SimpleNamespace as NS

import pytest

from rehand.hand.contact_continuity import ContactContinuity
from rehand.hand.cursor import PalmPoseEstimator
from rehand.hand.gestures import GestureObservation, hand_scale, tracking_point
from rehand.hand.session import TrackingState
from .test_partial_palm import feed, hand
from .test_simple_pipeline import Model, OPEN, build


def state():
    model = Model()
    model.allow_partial_palm = True
    model.require_measured_drag_release = True
    model.preserve_drag_on_finger_loss = True
    return build(model)


def begin_drag(s):
    feed(s, 1., hand(.9)); feed(s, 1.04, hand(.9))
    for i in range(12): feed(s, 1.10+i/30, hand(.12))
    assert s[3].left_pressed


def test_missing_fingers_keep_fresh_palm_moving_and_release_on_visible_opening():
    s = state()
    try:
        begin_drag(s)
        moves = len(s[3].moves)
        for i in range(12):
            hidden = hand(.12, hidden=(7, 8))
            hidden = replace(hidden, points=tuple((x+i*.001, y, z) for x, y, z in hidden.points))
            output = feed(s, 1.50+i/30, hidden)
            assert output.session.state == TrackingState.TRACKED
            assert s[3].left_pressed and s[2].visual_landmarks() is not None
        assert len(s[3].moves) > moves
        for i in range(5): feed(s, 2.0+i/30, hand(.9))
        assert s[3].actions == ['left_down', 'left_up']
        assert not s[3].left_pressed
    finally:
        s[-1].close(); s[2].close()


@pytest.mark.parametrize('stop', ['loss', 'pause', 'close'])
def test_palm_loss_and_cancellation_release_a_preserved_drag(stop):
    s = state()
    try:
        begin_drag(s)
        for i in range(12): feed(s, 1.5+i/30, hand(.12, hidden=(7, 8)))
        assert s[3].left_pressed
        if stop == 'loss':
            for i in range(14): feed(s, 2.+i/30, None)
        elif stop == 'pause': s[-1].suspend()
        else: s[-1].close()
        assert not s[3].left_pressed
        assert s[3].actions == ['left_down', 'left_up']
    finally:
        s[-1].close(); s[2].close()


def test_clipped_fingers_never_start_a_click_or_drag():
    s = state()
    try:
        for i in range(40): feed(s, 1.+i/30, hand(.12, hidden=(7, 8)))
        assert s[2].session.state == TrackingState.TRACKED
        assert s[3].moves and not s[3].actions
    finally:
        s[-1].close(); s[2].close()


def depth_hand(planar, depth):
    image = OPEN.landmarks()
    scale = hand_scale(image, 4/3)
    thumb = image.landmark[4]
    image.landmark[8] = NS(x=thumb.x+planar*scale/(4/3), y=thumb.y,
                           z=thumb.z+depth*scale/(4/3))
    return image


def test_weak_depth_only_release_is_unknown_and_can_never_create_contact():
    guard = ContactContinuity()
    opening = GestureObservation(pinch_released=True)
    image = depth_hand(.1, .5)
    assert guard.update(opening, image, 1., 4/3, held=False) == opening
    sample = guard.update(opening, image, 1.04, 4/3, held=True)
    assert not sample.pinch_available and not sample.pinch_released
    assert not sample.pinch_pressed and not sample.pinch_contact
    # A clear planar opening must bypass the guard immediately.
    assert guard.update(opening, depth_hand(.8, 0), 1.08, 4/3, held=True) == opening


def test_large_sustained_depth_opening_releases_but_one_spike_does_not():
    guard = ContactContinuity()
    opening = GestureObservation(pinch_released=True)
    image = depth_hand(.05, 1.4)
    assert not guard.update(opening, image, 1., 4/3, held=True).pinch_released
    assert not guard.update(opening, image, 1.06, 4/3, held=True).pinch_released
    assert guard.update(opening, image, 1.13, 4/3, held=True).pinch_released
    guard.reset()
    assert not guard.update(opening, image, 1.2, 4/3, held=True).pinch_released


def test_visible_knuckles_preserve_anchor_when_only_wrist_estimate_jumps_outside():
    estimator = PalmPoseEstimator()
    initial = estimator.update(OPEN.landmarks(), 640, 480, 1.)
    points = [(x+.02, y+.01, z) for x, y, z in OPEN.points]
    points[0] = (-.2, points[0][1], points[0][2])
    clipped = replace(OPEN, points=tuple(points)).landmarks()
    pose = estimator.update(clipped, 640, 480, 1.04)
    assert (pose.x, pose.y) == pytest.approx((initial.x+.02*640, initial.y+.01*480))
    assert abs(pose.x-tracking_point(clipped)[0]*640) > 50
    estimator.reset()
    reset = estimator.update(clipped, 640, 480, 1.08)
    assert reset.x == pytest.approx(tracking_point(clipped)[0]*640)
