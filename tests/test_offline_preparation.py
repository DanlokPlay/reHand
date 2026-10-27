from types import SimpleNamespace as NS
import json

import numpy as np
import pytest

from rehand.training.dataset import DatasetSession,export_verified
from rehand.training.offline_labels import choose_proposal,rotated_xy,restored_xy,temporal_flags
from rehand.training.video_import import select_indices,extract_recording
from rehand.training.video_recorder import VideoRecording
from rehand.training.review_location import locate_review,publish_review,PROJECT_POINTER
from rehand.training.window import TrainingWindow
from rehand.presentation import Snapshot
from rehand.camera.models import CapturedFrame
from .test_simple_pipeline import OPEN


def test_offline_preparation_works_without_archived_rtmpose_module(monkeypatch):
    from rehand.training.offline_labels import OfflineModels
    closed = []
    class Native:
        def detect(self,image):
            return NS(hand_landmarks=[OPEN.landmarks().landmark])
        def close(self): closed.append(True)
    monkeypatch.setattr(OfflineModels,'create',staticmethod(lambda video:Native()))
    model = OfflineModels()
    try:
        result = model.refine(np.zeros((480,640,3),np.uint8),None,None,marked=True)
        assert result['xy'] is not None
        assert result['provider'].startswith('MP')
    finally:
        model.close()
    assert closed==[True]


@pytest.mark.parametrize('k',[0,1,2,3])
def test_view_rotation_round_trip_preserves_original_pixel_coordinates(k):
    xy=np.array([[0,0],[159,119],[50.3,90.2],[159,0],[0,119]])
    np.testing.assert_allclose(restored_xy(rotated_xy(xy,k,160,120),k,160,120),xy,atol=1e-10)


def test_selection_has_full_clip_coverage_and_includes_mark_centers():
    times=np.arange(100)/30
    selected,priority=select_indices(times,20,[1.,2.])
    assert len(selected)==20 and len(set(selected))==20
    assert 30 in selected and 60 in selected
    assert min(selected)==0 and max(selected)==99
    assert priority.issubset(selected)
    assert len(select_indices(times,500)[0])==100
    with pytest.raises(ValueError):select_indices([1.,1.],5)


def test_medoid_uses_an_existing_pose_and_flags_cross_model_disagreement():
    xy=np.array([(p.x*640,p.y*480) for p in OPEN.landmarks().landmark])
    bad=xy.copy();bad[8]+=[100,0]
    result=choose_proposal([('MP forward',xy),('MP back',xy),('RTM view 0',xy),('RTM view 1',bad)],640,480)
    np.testing.assert_allclose(result['xy'],xy)
    assert 'models_disagree' in result['reasons']
    assert result['provider'] in ('MP forward','MP back','RTM view 0')
    empty=choose_proposal([],640,480)
    assert empty['xy'] is None and not any(empty['visible'])


def test_temporal_flag_masks_a_lone_outlier_without_inventing_coordinates():
    xy=np.array([(p.x*640,p.y*480) for p in OPEN.landmarks().landmark])
    neighbor=choose_proposal([('MP',xy)],640,480)
    bad=xy.copy();bad[8]+=[180,0]
    current=choose_proposal([('MP',bad)],640,480)
    temporal_flags(current,neighbor,neighbor)
    assert not current['visible'][8] and 'temporal_outlier' in current['reasons']
    np.testing.assert_array_equal(current['xy'],bad)


def test_extract_matches_vfr_trace_and_rejects_a_tampered_timestamp(tmp_path):
    recorder=VideoRecording(tmp_path/'raw','train',dict(fps=60,kind='camera'),'one',clock=lambda:0,queue_size=8)
    for i,at in enumerate((1.,1.02,1.08,1.12,1.25)):
        assert recorder.submit(CapturedFrame(i,at,np.full((120,160,3),i*30,np.uint8)),'one')
    recorder.mark(1.08,2);recorder.stop();assert recorder.wait(10)
    rows,audit=extract_recording(recorder.folder,tmp_path/'cache',5)
    assert audit['decoded']==5 and len(rows)==5 and audit['max_pts_error_ms']<.01
    assert rows[2]['video_seconds']==pytest.approx(.08)
    assert rows[2]['source_timestamp']==1.08 and rows[2]['marked']
    assert all(len(r['source_video_sha256'])==64 for r in rows)
    trace=recorder.folder/'frames.jsonl';data=[json.loads(s) for s in trace.read_text('utf8').splitlines()]
    data[2]['pts']+=10000;trace.write_text('\n'.join(json.dumps(r) for r in data),'utf8')
    with pytest.raises(ValueError,match='Время видео'):extract_recording(recorder.folder,tmp_path/'bad',5)


def test_manual_crop_preserves_coordinates_and_export_rejects_one_video_in_two_splits(tmp_path):
    for seed,role in enumerate(('train','val')):
        session=DatasetSession(tmp_path,role)
        image=np.random.default_rng(seed).integers(0,255,(120,160,3),np.uint8)
        xy=np.array([[30+j%5*10,30+j//5*10] for j in range(21)])
        row=session.add(image,1.,1,'hint',xy,crop_rect=(20,20,120,110))
        assert (row['width'],row['height'])==(100,90)
        assert row['keypoints'][0]==[10.,10.,2]
        row['source_video_sha256']='a'*64
        session.review(0,row['keypoints'],'open')
    with pytest.raises(ValueError,match='одного видео'):export_verified(tmp_path)


def test_review_only_window_has_source_context_and_cannot_open_a_camera(tmp_path,qt_application_owner):
    session=DatasetSession(tmp_path,'train')
    row=session.add(np.zeros((120,160,3),np.uint8),1.,1,'hint')
    row.update(video_seconds=5.2,source_label='Телефон',review_reasons=['models_disagree'])
    session.data['display_name']='ПРОБА';session.save()
    class Service:
        closed=False
        def latest(self):return Snapshot()
        def close(self):self.closed=True
    service=Service();window=TrainingWindow(service,tmp_path,review_only=True)
    window.timer.stop();window.record();window.camera()
    assert window.record_button.isHidden() and window.camera_button.isHidden()
    assert 'Телефон' in window.status.text() and 'модели расходятся' in window.status.text()
    assert 'ПРОБА' in window.sessions.currentText()
    window.close();assert service.closed


def test_saved_batch_preserves_capture_times_and_never_confirms_model_hints(tmp_path):
    import cv2
    from research.tools.prepare_recorded_frames import save_batch
    image=np.zeros((480,640,3),np.uint8);cache=tmp_path/'frame.jpg'
    cache.write_bytes(cv2.imencode('.jpg',image)[1].tobytes())
    xy=np.array([(p.x*640,p.y*480) for p in OPEN.landmarks().landmark])
    annotation=choose_proposal([('MP',xy)],640,480);annotation['visible'][8]=False
    row=dict(role='train',cache_image=str(cache),annotation=annotation,source_timestamp=1234.5,
        source_sequence=42,source_video_sha256='f'*64,source_recording='original-clip',
        source_kind='scrcpy',video_index=41,video_seconds=2.25,marker_distance=.1)
    session=save_batch(tmp_path/'data','pilot','ПРОБА',[row])
    saved=session.data['frames'][0]
    assert saved['source_timestamp']==1234.5 and saved['source_sequence']==42
    assert saved['video_index']==41 and saved['video_seconds']==2.25
    assert saved['source_video_sha256']=='f'*64 and saved['keypoints'][8][2]==0
    assert saved['contact'] is None and not saved['reviewed'] and not saved['no_hand']


def test_empty_frame_can_be_confirmed_without_inventing_a_contact_state(tmp_path):
    session=DatasetSession(tmp_path,'train')
    row=session.add(np.zeros((120,160,3),np.uint8),1.,0,'no hand')
    session.review(0,row['keypoints'],None,no_hand=True)
    assert row['reviewed'] and row['no_hand'] and row['contact']=='uncertain'
    assert not any(p[2] for p in row['keypoints'])


def test_review_location_is_shared_when_explorer_has_another_appdata(tmp_path):
    project=tmp_path/'project';project.mkdir()
    session=DatasetSession(tmp_path/'shared-data','train')
    writer_appdata=tmp_path/'package-cache';reader_appdata=tmp_path/'ordinary-appdata'
    report=dict(dataset=str(tmp_path/'shared-data'),pilot_session=str(session.folder),batches=[str(session.folder)])
    published=publish_review(report,project_root=project,local_appdata=writer_appdata)
    assert not (reader_appdata/'reHand/prepared-data/latest.json').exists()
    root,found=locate_review(project_root=project,local_appdata=reader_appdata)
    assert root==(tmp_path/'shared-data').resolve() and found==published
    assert json.loads((project/PROJECT_POINTER).read_text('utf8'))==published


def test_review_location_supports_legacy_and_explicit_dataset(tmp_path):
    project=tmp_path/'project';project.mkdir()
    session=DatasetSession(tmp_path/'shared-data','train')
    report=dict(dataset=str(session.folder.parent.parent),pilot_session=str(session.folder))
    publish_review(report,project_root=project,local_appdata=tmp_path/'appdata')
    (project/PROJECT_POINTER).unlink()
    root,found=locate_review(project_root=project,local_appdata=tmp_path/'appdata')
    assert root==session.folder.parent.parent.resolve() and found['pilot_session']==str(session.folder.resolve())
    explicit,found=locate_review(root,project_root=project,local_appdata=tmp_path/'empty')
    assert explicit==root and not found


def test_broken_project_pointer_does_not_silently_open_another_dataset(tmp_path):
    project=tmp_path/'project';project.mkdir()
    session=DatasetSession(tmp_path/'shared-data','train')
    publish_review(dict(dataset=str(session.folder.parent.parent)),project_root=project,local_appdata=tmp_path/'appdata')
    (project/PROJECT_POINTER).write_text(json.dumps(dict(dataset=str(tmp_path/'missing'))),'utf8')
    with pytest.raises(FileNotFoundError,match='Не найдены подготовленные серии'):
        locate_review(project_root=project,local_appdata=tmp_path/'appdata')
