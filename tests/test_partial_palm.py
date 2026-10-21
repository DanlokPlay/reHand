"""Cropped wrists keep motion; hidden pinch fingers never authorize clicks."""
from dataclasses import replace

import pytest

from rehand.hand.geometry import visible_palm_support
from rehand.hand.gestures import hand_scale
from rehand.hand.session import TrackingState
from rehand.config import HAND_TUNING
from .test_simple_pipeline import OPEN, Model, build, observe, acquire


def hand(gap=None, hidden=()):
    points=list(OPEN.points)
    if gap is not None:
        scale=hand_scale(OPEN.landmarks(),4/3)
        x,y,z=points[4]
        points[8]=(x+gap*scale/(4/3),y,z)
    # Wrist leaves the bottom, all four knuckles remain in the image.
    points=[(x,y+.25,z) for x,y,z in points]
    for index in hidden:
        x,y,z=points[index]
        points[index]=(1.1,y,z)
    return replace(OPEN,points=tuple(points))


def system(partial=True):
    model=Model()
    model.allow_partial_palm=partial
    return build(model)


def feed(state,at,sample):
    output=observe(state,at,hand=sample)
    state[-1].apply(output,state[-1].begin())
    return output


@pytest.mark.parametrize('hidden',[(),(13,),(5,17)])
def test_visible_palm_accepts_cropped_wrist_and_some_knuckles(hidden):
    assert visible_palm_support(hand(hidden=hidden).landmarks()) == (len(hidden)<2)


def test_excessive_unseen_wrist_extrapolation_is_not_motion_evidence():
    sample=hand()
    points=list(sample.points)
    points[0]=(.5,1.5,0)
    assert not visible_palm_support(replace(sample,points=tuple(points)).landmarks())


@pytest.mark.parametrize('partial',[False,True])
def test_partial_hand_can_acquire_only_for_the_opted_in_model(partial):
    state=system(partial)
    try:
        feed(state,1.0,hand())
        output=feed(state,1.04,hand())
        assert (output.session.state==TrackingState.TRACKED)==partial
        assert bool(state[3].moves)==partial
    finally:
        state[-1].close();state[2].close()


def test_wrist_crossing_the_border_keeps_the_same_session_and_moves_cursor():
    state=system()
    try:
        previous=acquire(state)
        output=feed(state,1.08,hand())
        assert output.session.state==TrackingState.TRACKED
        assert output.session.session_id==previous.session.session_id
        assert output.cursor_position is not None and state[3].moves
        assert state[2].pinch_available
    finally:
        state[-1].close();state[2].close()


def test_two_visible_short_pinches_click_with_wrist_outside():
    state=system()
    try:
        feed(state,1.0,hand(.9));feed(state,1.04,hand(.9))
        for index in range(18):
            elapsed=index/30
            closed=elapsed<.13 or .23<=elapsed<.37
            feed(state,1.10+elapsed,hand(.12 if closed else .65))
        assert state[3].actions==['click','click']
        assert not state[3].left_pressed
    finally:
        state[-1].close();state[2].close()


def test_hidden_pinch_fingers_release_drag_while_visible_palm_stays_tracked():
    state=system()
    try:
        feed(state,1.0,hand(.9));feed(state,1.04,hand(.9))
        for index in range(12):feed(state,1.10+index/30,hand(.12))
        assert state[3].left_pressed
        for index in range(12):
            output=feed(state,1.50+index/30,hand(.12,hidden=(7,8)))
            assert output.session.state==TrackingState.TRACKED
        assert not state[2].pinch_available
        assert not state[3].left_pressed
        assert state[3].actions==['left_down','left_up']
    finally:
        state[-1].close();state[2].close()


def test_too_little_palm_stops_input_then_return_requires_acquisition():
    state=system()
    try:
        acquire(state)
        for index in range(12):
            output=feed(state,1.10+index/30,hand(hidden=(5,9,13)))
            assert output.cursor_position is None
        assert output.session.state==TrackingState.LOST
        assert feed(state,1.6,hand()).session.state==TrackingState.HOLD
        assert feed(state,1.64,hand()).session.state==TrackingState.TRACKED
    finally:
        state[-1].close();state[2].close()
