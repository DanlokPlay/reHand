import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rehand.training.dataset import DatasetSession,export_verified
from rehand.training.recorder import DataRecorder
from rehand.training.window import TrainingWindow


def add(session,seed=0,at=1.):
    frame=np.random.default_rng(seed).integers(0,255,(240,320,3),np.uint8)
    points=np.array([[60+(j%5)*30,50+(j//5)*25] for j in range(21)],float)
    original=points.copy()
    row=session.add(frame,at,round(at*100),'соедините пальцы',points,provider='draft')
    np.testing.assert_array_equal(points,original)
    return row


def test_capture_hints_never_become_labels_and_invalid_review_is_not_saved(tmp_path):
    session=DatasetSession(tmp_path,'train');row=add(session)
    assert not row['reviewed'] and row['contact'] is None
    with pytest.raises(ValueError):session.review(0,row['keypoints'],None)
    points=np.array(row['keypoints']);points[8,0]=-1
    with pytest.raises(ValueError):session.review(0,points,'closed')
    assert not DatasetSession.load(session.folder).data['frames'][0]['reviewed']
    session.review(0,row['keypoints'],'closed')
    assert DatasetSession.load(session.folder).data['frames'][0]['contact']=='closed'


def test_export_keeps_recordings_separate_and_ignores_drafts_and_hidden_points(tmp_path):
    for i,role in enumerate(('train','val','test')):
        session=DatasetSession(tmp_path,role);row=add(session,i)
        row['keypoints'][8]=[123,123,0]
        session.review(0,row['keypoints'],'open')
        add(session,i+3,2.)
    assert export_verified(tmp_path)==dict(train=1,val=1,test=1)
    data=json.loads((tmp_path/'export/train.json').read_text('utf8'))
    assert len(data['images'])==1
    assert data['annotations'][0]['keypoints'][24:27]==[0,0,0]
    assert data['annotations'][0]['num_keypoints']==20
    for role in ('train','val','test'):
        data=json.loads((tmp_path/f'export/{role}.json').read_text('utf8'))
        assert (tmp_path/data['images'][0]['file_name']).is_file()


def test_no_hand_is_retained_for_audit_and_not_used_as_pose(tmp_path):
    for i,role in enumerate(('train','val','test')):
        session=DatasetSession(tmp_path,role);row=add(session,i)
        session.review(0,row['keypoints'],'open')
        row=add(session,i+4,2.)
        points=np.array(row['keypoints']);before=points.copy()
        session.review(1,points,'uncertain',no_hand=True)
        np.testing.assert_array_equal(points,before)
    export_verified(tmp_path)
    manifest=json.loads((tmp_path/'export/manifest.json').read_text('utf8'))
    assert len(manifest['frames'])==6 and sum(row['no_hand'] for row in manifest['frames'])==3


def test_export_rejects_split_leakage_and_missing_splits(tmp_path):
    session=DatasetSession(tmp_path,'train');row=add(session)
    session.review(0,row['keypoints'],'open')
    with pytest.raises(ValueError,match='трёх отдельных'):export_verified(tmp_path)
    session=DatasetSession(tmp_path,'val');row=add(session)
    session.review(0,row['keypoints'],'open')
    with pytest.raises(ValueError,match='Одинаковое'):export_verified(tmp_path)


def test_export_rejects_changed_image(tmp_path):
    session=DatasetSession(tmp_path,'train');row=add(session)
    session.review(0,row['keypoints'],'open')
    (session.folder/row['image']).write_bytes(b'changed')
    with pytest.raises(ValueError,match='изменено'):export_verified(tmp_path)


def test_model_failure_still_saves_unlabelled_frame(tmp_path,monkeypatch):
    def fail(options):raise RuntimeError('no model')
    monkeypatch.setattr('rehand.training.recorder.mp.tasks.vision.HandLandmarker.create_from_options',fail)
    recorder=DataRecorder();session=DatasetSession(tmp_path,'train')
    try:recorder.submit(session,np.zeros((100,100,3),np.uint8),1.,1,'close')
    finally:recorder.finish()
    assert len(session.data['frames'])==1 and recorder.pending==0
    assert session.data['frames'][0]['keypoints']==[[0.,0.,0]]*21
    assert recorder.error and not session.data['frames'][0]['reviewed']
    recorder.finish()


def test_review_window_persists_drafts_and_confirms_only_by_user(tmp_path,qt_application_owner):
    session=DatasetSession(tmp_path,'train');add(session);add(session,1,2.)
    class Service:
        closed=False
        def latest(self):return NS(ready=False,frame=None,error='')
        def close(self):self.closed=True
    service=Service();window=TrainingWindow(service,tmp_path)
    window.timer.stop();window.show();qt_application_owner.processEvents()
    window.contact.setCurrentIndex(window.contact.findData('closed'))
    window.canvas.points[8][0]+=2;window.edited();window.slider.setValue(1)
    saved=DatasetSession.load(session.folder).data['frames'][0]
    assert saved['contact']=='closed' and not saved['reviewed']
    window.slider.setValue(0);window.review()
    assert DatasetSession.load(session.folder).data['frames'][0]['reviewed']
    assert window.index==1
    window.close();assert service.closed


def test_finetune_config_uses_only_verified_split_exports(tmp_path):
    from research.tools.prepare_rtmpose_finetune import prepare,BASE
    dataset=tmp_path/'dataset'
    for i,role in enumerate(('train','val','test')):
        session=DatasetSession(dataset,role);row=add(session,i)
        session.review(0,row['keypoints'],'open')
    source=tmp_path/'mmpose';base=source/BASE
    base.parent.mkdir(parents=True);base.write_text('# synthetic source placeholder')
    weights=tmp_path/'draft.pth';weights.write_bytes(b'synthetic test')
    destination=tmp_path/'finetune.py'
    assert prepare(dataset,source,weights,destination)==dict(train=1,val=1,test=1)
    text=destination.read_text('utf8');compile(text,str(destination),'exec')
    assert "type='OneHand10KDataset'" in text and "ann_file='export/test.json'" in text
    assert str(dataset.resolve().as_posix()) in text and 'resume = False' in text


def test_capture_service_can_deliver_frames_without_running_gesture_models(tmp_path):
    from rehand.training.recorder import CaptureOnlyModel
    from .test_application import build,wait_for
    service,mouse=build(tmp_path,model_factory=CaptureOnlyModel)
    try:
        service.start()
        wait_for(lambda:service.latest().ready and service.latest().frame_sequence>=2)
        assert service.latest().frame is not None
        assert not service.latest().enabled and service.pipeline.last_landmarks is None
        assert not mouse.moves and not mouse.left_pressed
    finally:
        service.close();assert service.wait_closed(3)


def test_trial_smoke_selects_its_test_session_even_when_names_sort_differently(monkeypatch):
    from datetime import datetime,timezone
    from rehand.training import smoke
    class FixedDate:
        @staticmethod
        def now(tz):return datetime(2026,10,22,0,0,0,tzinfo=timezone.utc)
    ids=iter(('cccccc','aaaaaa','bbbbbb'))
    monkeypatch.setattr('rehand.training.dataset.datetime',FixedDate)
    monkeypatch.setattr('rehand.training.dataset.uuid.uuid4',lambda:NS(hex=next(ids)))
    class Model:
        def __init__(self,**kwargs):assert not kwargs
        def submit(self,*args):pass
        def latest(self):return NS(hands=(),palm_motion=None)
        def close(self):pass
        def wait_closed(self,timeout):return True
    monkeypatch.setattr(smoke,'AsyncHandLandmarker',Model)
    smoke.check_trial()
