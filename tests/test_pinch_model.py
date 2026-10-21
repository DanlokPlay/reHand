import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import pytest
from rehand.hand.pinch_model import FEATURE_COUNT, PinchModel, ProfileStore, apply_prediction, features, fit, train_repetitions
from rehand.hand.pinch_calibration import PinchCalibration
from rehand.hand.gestures import GestureObservation
from rehand.hand.gesture_engine import GestureEngine
from rehand.hand.controller import HandController, PinchState, CommandType

SAMPLES=json.loads((Path(__file__).parent/'fixtures/live_pinch_depth.json').read_text())['samples']
def hand(points):
    return SimpleNamespace(landmark=[SimpleNamespace(x=x,y=y,z=z) for x,y,z in points])
def vector(sample,scale=1):
    im=[(.5+(x-.5)*scale,.5+(y-.5)*scale,z*scale) for x,y,z in sample['image']]
    return features(hand(im),hand(sample['world']),sample['width']/sample['height'])
def rows(label,count=40,seed=1):
    return (np.random.default_rng(seed).normal(0,.02,(count,FEATURE_COUNT))+label).tolist()

def test_profile_learns_recorded_shapes_and_separates_unseen_samples():
    opened=[s for s in SAMPLES if not s['pressed']]; closed=[s for s in SAMPLES if s['pressed']]
    training=opened[:24]+closed[:20]
    model=fit([vector(s) for s in training],[int(s['pressed']) for s in training])
    for sample in opened[24:]+closed[20:]:
        p=model.probability(vector(sample))
        assert (p>.85 if sample['pressed'] else p<.15)
    assert PinchModel.from_dict(model.to_dict())==model

def test_occluded_index_is_learned_from_both_poses_and_passes_contiguous_held_out_tails():
    blocks=json.loads((Path(__file__).parent/'fixtures/live_pinch_occlusion.json').read_text())['blocks']
    result=train_repetitions(blocks)
    assert result.model and result.sensitivity>=.90 and result.specificity>=.98
    assert len(result.model.centers)<=400
    assert PinchModel.from_dict(result.model.to_dict())==result.model
    assert result.model.probability([5.]*FEATURE_COUNT) is None
    for block in blocks:
        split=int(len(block)*.7)
        normalized=np.clip((np.asarray(block[split:])-result.model.center)/result.model.scale,-8,8)
        assert not np.any(np.all(np.isclose(normalized[:,None,:],result.model._kernel_centers[None,:,:]),axis=2))
    controller,engine=HandController(),GestureEngine(); events=[]
    for index in range(65):
        now=1+index/30
        pressed=1.10<=now<1.20 or 1.33<=now<1.43 or 1.7<=now<2.4
        row=blocks[3 if pressed else 2][-8]
        measured=apply_prediction(GestureObservation(),result.model.probability(row),
            already_pressed=controller.pinch_was_pressed,dragging=controller.pinch_dragging,required=True)
        events.extend(c.type for c in controller.update(engine.update(measured,now),now=now))
    assert events==[CommandType.CLICK,CommandType.CLICK,CommandType.LEFT_DOWN,CommandType.LEFT_UP]
    from .test_sideways_gestures import rotated
    from .test_scroll import SCROLL_HAND
    from .helpers import v_hand
    from rehand.hand.gestures import observe_gestures
    for pose in (SCROLL_HAND.landmarks().landmark,v_hand().landmark):
        for yaw in (0,30,60,75):
            image,world=rotated(pose,yaw)
            base=observe_gestures(image,frame_aspect=4/3,world_landmarks=world)
            measured=apply_prediction(base,result.model.probability(features(image,world,4/3)),required=True)
            assert not measured.pinch_pressed
            assert measured.v_sign==base.v_sign and measured.scroll_direction==base.scroll_direction

@pytest.mark.parametrize('scale',[.1,.5,2])
def test_features_do_not_learn_hand_position_or_camera_distance(scale):
    sample=SAMPLES[0]
    assert np.allclose(vector(sample),vector(sample,scale))
    moved=dict(sample,image=[(x+.03,y-.04,z) for x,y,z in sample['image']])
    assert np.allclose(vector(sample),vector(moved))

def test_other_fingertips_cannot_become_a_shortcut_for_contact():
    sample=SAMPLES[0]
    changed=dict(sample,image=[list(p) for p in sample['image']],world=[list(p) for p in sample['world']])
    for group in ('image','world'):
        for index in (10,11,12,14,15,16,18,19,20):
            changed[group][index][1] += .1
    assert np.allclose(vector(sample),vector(changed))

def test_independent_repetition_rejects_inverted_and_indistinguishable_labels():
    opened,closed=rows(0),rows(1)
    valid=train_repetitions([opened,closed,rows(0,seed=4),rows(1,seed=5)])
    assert valid.model and valid.specificity==1 and valid.sensitivity==1
    assert train_repetitions([opened,closed,closed,opened]).model is None
    assert train_repetitions([opened,opened,opened,opened]).model is None

@pytest.mark.parametrize('bad',[{}, {'version':9}, {'version':1,'center':[float('nan')]*FEATURE_COUNT}])
def test_corrupt_profiles_are_ignored_and_camera_identity_is_preserved(bad,tmp_path):
    path=tmp_path/'profiles.json'; path.write_text(json.dumps({'camera-a':bad}))
    assert not ProfileStore(path).models
    model=fit(rows(0)+rows(1),[0]*40+[1]*40)
    store=ProfileStore(path); store.models['camera-a']=model; store.save()
    assert ProfileStore(path).models['camera-a']==model
    assert 'camera-b' not in ProfileStore(path).models

def test_missing_world_is_uncertain_and_clipped_tips_cannot_press():
    opened=GestureObservation()
    missing=apply_prediction(opened,None,required=True)
    assert not missing.pinch_available and not missing.pinch_released
    clipped=apply_prediction(replace(opened,pinch_available=False,pinch_released=False),.99)
    assert not clipped.pinch_pressed and not clipped.pinch_released

def test_profile_uses_the_same_click_drag_and_release_lifecycle():
    controller,engine=HandController(),GestureEngine(); events=[]
    for i in range(65):
        now=1+i/30
        closed=1.10<=now<1.20 or 1.33<=now<1.43 or 1.7<=now<2.4
        measured=apply_prediction(GestureObservation(),.99 if closed else .01,
            already_pressed=controller.pinch_was_pressed,dragging=controller.pinch_dragging)
        events.extend(c.type for c in controller.update(engine.update(measured,now),now=now))
    assert events==[CommandType.CLICK,CommandType.CLICK,CommandType.LEFT_DOWN,CommandType.LEFT_UP]
    assert controller.pinch_state==PinchState.OPEN

def test_capture_needs_explicit_confirmation_and_recovers_after_camera_gap():
    clock=[0.]; session=PinchCalibration(lambda:clock[0]); value=rows(0,count=1)[0]
    with ThreadPoolExecutor(max_workers=1) as executor:
        session.sample(value,0)
        assert session.status(executor).samples==0
        assert session.capture()
        session.sample(value,1); clock[0]=5
        state=session.status(executor)
        assert state.step==0 and not state.recording and not state.can_apply
        assert not session.capture()
        session.sample(value,5); assert session.capture()
        for i in range(30): session.sample(value,5+i/10)
        clock[0]=9.1
        assert session.status(executor).step==1
        session.cancel(); assert not session.capture()

def test_numeric_report_preserves_explicit_labels_and_all_landmarks_without_video(tmp_path):
    clock=[0.]; path=tmp_path/'last.json'
    session=PinchCalibration(lambda:clock[0],diagnostic_path=path,camera_id='camera-a')
    image,world=hand(SAMPLES[0]['image']),hand(SAMPLES[0]['world'])
    with ThreadPoolExecutor(max_workers=1) as executor:
        for block in range(4):
            value=rows(block%2,count=1)[0]
            session.sample(value,clock[0]); assert session.capture()
            start=clock[0]
            for index in range(40):
                session.sample(value,start+index/10,image=image,world=world,aspect=4/3)
            clock[0]+=4.1
            session.status(executor)
        session.future.result(timeout=2)
        assert session.status(executor).can_apply
    report=json.loads(path.read_text(encoding='utf-8'))
    assert report['camera_id']=='camera-a' and report['result']['accepted']
    assert [len(b) for b in report['blocks']]==[40]*4
    assert report['raw_blocks'][1][0]['image']==SAMPLES[0]['image']
    assert report['raw_blocks'][1][0]['world']==SAMPLES[0]['world']
    assert set(report['raw_blocks'][1][0])=={'image','world','features','aspect','at'}
