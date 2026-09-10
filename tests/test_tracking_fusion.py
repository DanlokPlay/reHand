from rehand.hand.fusion import (
    FlowTransform,
    PalmObservation,
    TimestampedTransformHistory,
    TrackingFusion,
)
from rehand.hand.optical_flow import FlowEstimate


def observation(timestamp, x=0.4, y=0.5, scale=0.1):
    return PalmObservation(timestamp, x, y, scale)


def test_history_propagates_landmark_to_latest_frame():
    history = TimestampedTransformHistory()
    history.append(FlowTransform(1.0, 1.1, 0.02, -0.01, 1.0, True))
    history.append(FlowTransform(1.1, 1.2, 0.03, 0.01, 1.1, True))

    current = history.propagate(observation(1.0), 1.2)

    assert current is not None
    assert abs(current.x - 0.45) < 1e-8
    assert abs(current.y - 0.50) < 1e-8
    assert abs(current.scale - 0.11) < 1e-8


def test_history_rejects_gap_or_unreliable_transform():
    history = TimestampedTransformHistory()
    history.append(FlowTransform(1.0, 1.1, 0.02, 0.0, 1.0, False))

    assert history.propagate(observation(1.0), 1.1) is None
    assert history.propagate(observation(1.0), 1.2) is None


def test_fusion_does_not_jump_on_small_delayed_correction():
    fusion = TrackingFusion()
    fusion.accept_landmark(observation(2.0), 2.0)
    first = fusion.apply_flow(FlowEstimate(2.1, dx=0.02, reliable=True))
    assert first.pose is not None
    before = first.pose.x

    corrected = fusion.accept_landmark(observation(2.0, x=0.405), 2.1)

    assert corrected.reliable
    assert corrected.pose is not None
    assert corrected.pose.x == before
    after = fusion.apply_flow(FlowEstimate(2.15, reliable=True))
    assert after.pose is not None
    assert before < after.pose.x < 0.425


def test_fusion_holds_on_large_disagreement():
    fusion = TrackingFusion()
    fusion.accept_landmark(observation(3.0), 3.0)

    result = fusion.accept_landmark(observation(3.01, x=0.8), 3.01)

    assert result.hold_required
    assert not result.reliable
