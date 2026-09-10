from rehand.hand.session import HandSession, TrackingState


def test_session_transitions_by_time_without_losing_identity():
    session = HandSession()
    started = session.observe_landmark(1.0, palm_safe=True)

    assert started.started
    assert session.update(1.10, flow_valid=True).state == TrackingState.TRACKED
    assert session.update(1.18, flow_valid=True).state == TrackingState.PREDICTED
    assert session.update(1.25, flow_valid=True).state == TrackingState.HOLD
    lost = session.update(1.36, flow_valid=False)
    assert lost.state == TrackingState.LOST
    assert lost.became_lost


def test_return_before_lost_keeps_session_id():
    session = HandSession()
    first = session.observe_landmark(2.0)
    assert session.update(2.25, flow_valid=False).state == TrackingState.HOLD

    returned = session.observe_landmark(2.30)

    assert not returned.started
    assert returned.session_id == first.session_id


def test_cropped_fragment_does_not_keep_session_alive():
    session = HandSession()
    session.observe_landmark(3.0, palm_safe=True)
    session.observe_landmark(3.20, palm_safe=False)

    lost = session.update(3.36, flow_valid=True, palm_safe=False)

    assert lost.state == TrackingState.LOST
