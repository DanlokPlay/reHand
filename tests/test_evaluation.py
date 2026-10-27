import numpy as np
import pytest

from rehand.evaluation.metrics import contact_metrics, pose_metrics, replay_metrics, validate_replay_frames


def test_contact_abstentions_and_missing_are_not_removed_from_denominator():
    rows = [dict(expected='open',predicted=p) for p in ('open','closed','uncertain','unavailable')]
    rows += [dict(expected='closed',predicted='closed'),dict(expected='uncertain',predicted='open')]
    result = contact_metrics(rows)
    assert result['frames']==5 and result['accuracy_all']==.4
    assert result['recall']==dict(open=.25,closed=1.)
    assert result['excluded_ambiguous_truth']==1 and result['decision_coverage']==.6


def test_pose_visibility_missing_frames_and_roi_pck_have_distinct_denominators():
    expected = np.zeros((21,2))
    predicted = expected.copy(); predicted[1,0] = 10
    visible = [True,True]+[False]*19
    rows = [dict(expected_xy=expected,visible=visible,scale_px=100,xy=predicted),
            dict(expected_xy=expected,visible=visible,scale_px=100,xy=None)]
    result = pose_metrics(rows)
    assert result['epe_detected_px']==5
    assert result['visible_joints']==4 and result['detected_visible_joints']==2
    assert result['pck_05_all']==.25 and result['pck_10_all']==.5
    assert result['detected_frames']==1 and result['frames']==2


def test_fresh_coverage_uses_completion_to_expiration_union_and_includes_start_gap():
    samples = [dict(hands=1,source_s=0.,completed_s=.02,age_ms=20,state='TRACKED'),
               dict(hands=1,source_s=.05,completed_s=.07,age_ms=20,state='TRACKED'),
               dict(hands=1,source_s=.2,completed_s=.31,age_ms=110,state='LOST')]
    result = replay_metrics(samples,.4)
    assert result['fresh_hand_time_fraction']==pytest.approx(.12/.4)
    assert result['longest_without_fresh_hand_ms']==pytest.approx(260)
    assert result['hand_results_within_90ms']==2


def test_hidden_points_do_not_influence_pose_error():
    expected = np.zeros((21,2)); predicted = np.full((21,2),999.)
    predicted[0] = [0.,0.]
    result = pose_metrics([dict(expected_xy=expected,xy=predicted,visible=[True]+[False]*20,scale_px=100)])
    assert result['epe_detected_px']==0 and result['pck_05_all']==1


def test_contact_rejects_invalid_prediction_label():
    with pytest.raises(ValueError):
        contact_metrics([dict(expected='open',predicted='guessed')])


@pytest.mark.parametrize('second_time',[1.,.9,float('nan')])
def test_replay_rejects_repeated_backwards_or_nonfinite_source_times(second_time):
    rows=[dict(clip='a',camera='webcam',video_seconds=t,cache_image='saved.jpg',source_image_sha256='a'*64)
          for t in (1.,second_time)]
    with pytest.raises(ValueError):
        validate_replay_frames(rows)
