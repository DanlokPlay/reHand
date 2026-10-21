from rehand.hand.session import HandSession, TrackingState


def test_session_transitions_by_time_without_losing_identity():
    session = HandSession()
    candidate = session.observe_landmark(1.0, palm_safe=True)
    started = session.observe_landmark(1.02, palm_safe=True)

    assert candidate.state == TrackingState.HOLD
    assert started.started
    assert session.update(1.06, flow_valid=True).state == TrackingState.TRACKED
    assert session.update(1.10, flow_valid=True).state == TrackingState.TRACKED
    assert session.update(1.13, flow_valid=True).state == TrackingState.PREDICTED
    assert session.update(1.22, flow_valid=True).state == TrackingState.HOLD
    lost = session.update(1.35, flow_valid=False)
    assert lost.state == TrackingState.LOST
    assert lost.became_lost


def test_return_before_lost_keeps_session_id():
    session = HandSession()
    session.observe_landmark(2.0)
    first = session.observe_landmark(2.02)
    assert session.update(2.24, flow_valid=False).state == TrackingState.HOLD

    returned = session.observe_landmark(2.25)

    assert not returned.started
    assert returned.session_id == first.session_id


def test_15_fps_landmarks_do_not_alternate_with_hold_without_optical_flow():
    session = HandSession()
    session.observe_landmark(1.0)
    session.observe_landmark(1.0 + 1 / 15)

    assert session.update(1.0 + 2 / 15 - 0.005, flow_valid=False).state == TrackingState.TRACKED
    session.observe_landmark(1.0 + 2 / 15)
    assert session.update(1.0 + 3 / 15 - 0.005, flow_valid=False).state == TrackingState.TRACKED


def test_cropped_fragment_does_not_keep_session_alive():
    session = HandSession()
    session.observe_landmark(3.0, palm_safe=True)
    session.observe_landmark(3.20, palm_safe=False)

    lost = session.update(3.36, flow_valid=True, palm_safe=False)

    assert lost.state == TrackingState.LOST
