from dataclasses import replace
import json
from pathlib import Path
import threading

import av
import numpy as np
import pytest
from PySide6.QtCore import Qt,QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QDialog,QScrollArea

from rehand.camera.models import CapturedFrame
from rehand.hand.cursor import ScreenRect
from rehand.presentation import Snapshot
from rehand.settings import Settings,SettingsStore
from rehand.training.video_recorder import VideoRecording
from rehand.training.video_sources import RecordingSources
from rehand.training.video_window import VideoRecordingWindow
from rehand.virtual_mouse import VirtualMouse
from .test_application import Sources,Source,Model,wait_for


def packet(sequence,at,shape=(120,160,3),value=30):
    return CapturedFrame(sequence,at,np.full(shape,value,np.uint8))


def recording(root,**kwargs):
    return VideoRecording(root,'train',dict(fps=60,kind='camera'),'camera-one',clock=lambda:0,**kwargs)


def finish(recorder):
    recorder.stop();assert recorder.wait(10)
    return json.loads((recorder.folder/'session.json').read_text('utf8'))


def test_mp4_keeps_real_irregular_times_and_marker_points_to_shown_frame(tmp_path):
    recorder=recording(tmp_path,queue_size=16)
    for sequence,at in ((1,1.),(2,1.02),(5,1.08),(6,1.18)):
        assert recorder.submit(packet(sequence,at,value=sequence*20),'camera-one')
    assert recorder.mark(1.08,5)
    data=finish(recorder)
    with av.open(str(recorder.folder/'video.mp4')) as video:
        frames=list(video.decode(video=0))
    assert len(frames)==4
    assert [float(f.pts*f.time_base) for f in frames]==pytest.approx([0.,.02,.08,.18],abs=.001)
    assert data['frames']==4 and data['upstream_skipped']==2 and data['status']=='complete'
    assert data['measured_fps']==pytest.approx(3/.18)
    marker=json.loads((recorder.folder/'markers.jsonl').read_text('utf8').strip())
    assert marker['source_sequence']==5 and marker['video_seconds']==pytest.approx(.08)
    assert not data['video_has_skeleton'] and not data['video_mirrored']


def test_full_sixty_frame_stream_is_recorded_without_a_gui_tick(tmp_path):
    recorder=recording(tmp_path,queue_size=64)
    for i in range(60):assert recorder.submit(packet(i,1+i/60,value=i),'camera-one')
    data=finish(recorder)
    assert data['frames']==60 and data['queue_dropped']==0
    assert data['measured_fps']==pytest.approx(60)
    with av.open(str(recorder.folder/'video.mp4')) as video:assert sum(1 for _ in video.decode(video=0))==60


def test_images_are_owned_and_odd_sizes_are_padded_without_cropping(tmp_path):
    recorder=recording(tmp_path)
    first=packet(1,1.,shape=(121,159,3),value=0)
    recorder.submit(first,'camera-one');first.image[:]=255
    data=finish(recorder)
    with av.open(str(recorder.folder/'video.mp4')) as video:decoded=next(video.decode(video=0)).to_ndarray(format='bgr24')
    assert decoded.shape[:2]==(122,160) and decoded[:120,:158].max()<4
    assert data['frame_size']==[159,121] and data['encoded_size']==[160,122]


def test_bounded_queue_reports_drops_without_blocking_capture(tmp_path):
    entered,release=threading.Event(),threading.Event()
    class SlowWriter:
        def __init__(self,*args):pass
        def write(self,*args):entered.set();assert release.wait(3)
        def close(self):pass
    recorder=recording(tmp_path,queue_size=1,writer_factory=SlowWriter)
    try:
        assert recorder.submit(packet(1,1.),'camera-one');assert entered.wait(2)
        assert recorder.submit(packet(2,1.02),'camera-one')
        assert not recorder.submit(packet(3,1.04),'camera-one')
        assert not recorder.submit(packet(3,1.04),'camera-one')
        assert recorder.status().dropped==1
    finally:release.set();data=finish(recorder)
    assert data['frames']==2 and data['queue_dropped']==1 and data['ignored']==1


@pytest.mark.parametrize('change',['source','dimensions','sensor'])
def test_source_or_size_change_finishes_before_mixing_frames(tmp_path,change):
    recorder=recording(tmp_path)
    assert recorder.submit(packet(1,1.),'camera-one')
    frame=packet(2,1.02,shape=(120,162,3) if change=='dimensions' else (120,160,3))
    if change=='sensor':frame=replace(frame,source_size=(1920,1080))
    assert not recorder.submit(frame,'other' if change=='source' else 'camera-one')
    assert recorder.wait(10)
    data=json.loads((recorder.folder/'session.json').read_text('utf8'))
    assert data['frames']==1 and data['status']=='error' and data['error']


@pytest.mark.parametrize('phase',['open','close'])
def test_writer_failures_are_reported_and_not_called_success(tmp_path,phase):
    class BrokenWriter:
        def __init__(self,*args):
            if phase=='open':raise OSError('synthetic disk error')
        def write(self,*args):pass
        def close(self):raise OSError('synthetic finalization error')
    recorder=recording(tmp_path,writer_factory=BrokenWriter)
    recorder.submit(packet(1,1.),'camera-one')
    data=finish(recorder)
    assert data['status']=='error' and recorder.status().error


def test_empty_recording_and_old_frames_are_not_reported_as_video(tmp_path):
    recorder=VideoRecording(tmp_path,'test',{},'one',clock=lambda:5.)
    assert not recorder.submit(packet(1,4.9),'one')
    data=finish(recorder)
    assert data['status']=='empty' and data['frames']==0
    assert not (recorder.folder/'video.mp4').exists()


class PreviewService:
    def __init__(self):
        self.settings=Settings()
        self.closed=False
        self.state=Snapshot(ready=True,frame=np.zeros((120,160,3),np.uint8),
            source_name='Synthetic camera',frame_timestamp=1.,frame_sequence=1,camera_fps=60)
    def latest(self):return self.state
    def close(self):self.closed=True


def test_space_marks_while_controls_have_focus_and_stop_finishes_video(tmp_path,qt_application_owner):
    service=PreviewService();sources=RecordingSources(Sources());sources.source_key='camera-one'
    factory=lambda *args:VideoRecording(*args,clock=lambda:0)
    window=VideoRecordingWindow(service,sources,tmp_path,recorder_factory=factory)
    window.timer.stop();window.show();window.activateWindow();qt_application_owner.processEvents()
    try:
        window.toggle_recording();assert window.recording.status().active
        sources.received(packet(1,1.),'camera-one')
        for widget in (window,window.role,window.mirror,window.record_button):
            widget.setFocus();QTest.keyClick(widget,Qt.Key_Space);qt_application_owner.processEvents()
        assert window.recording.status().active
        assert window.recording.status().markers==4
        assert not window.camera_button.isEnabled()
        window.toggle_recording();assert window.recording.wait(10);window.tick()
        assert window.camera_button.isEnabled() and 'Сохранено' in window.status.text()
    finally:
        window.close()
        if window.recording is not None:assert window.recording.wait(10)
    assert service.closed


def test_window_stops_on_disconnection_and_finalizes_on_close(tmp_path,qt_application_owner):
    service=PreviewService();sources=RecordingSources(Sources());sources.source_key='camera-one'
    window=VideoRecordingWindow(service,sources,tmp_path,
        recorder_factory=lambda *args:VideoRecording(*args,clock=lambda:0))
    window.timer.stop();window.toggle_recording();sources.received(packet(1,1.),'camera-one')
    service.state=replace(service.state,ready=False,error='disconnected')
    window.tick();assert not window.recording.status().active
    assert window.recording.wait(10);window.tick()
    assert 'disconnected' in window.status.text() and 'Сохранено' not in window.status.text()
    window.close();assert service.closed


@pytest.mark.parametrize('kind',['camera','scrcpy'])
@pytest.mark.parametrize('found',[True,False])
def test_service_tap_records_both_sources_with_preview_without_windows_input(tmp_path,kind,found):
    from rehand.application import ApplicationService
    from rehand.training.recorder import CaptureOnlyModel
    store=SettingsStore(tmp_path/'settings.json');store.save(Settings(source=kind,phone_fps=60))
    sources=RecordingSources(Sources(Source()))
    screen=ScreenRect(0,0,1920,1080);mouse=VirtualMouse(screen)
    service=ApplicationService(screen,mouse,store=store,sources=sources,model_factory=Model if found else CaptureOnlyModel)
    recorder=None
    try:
        service.start();wait_for(lambda:service.latest().ready and sources.source_key is not None)
        recorder=VideoRecording(tmp_path/'videos','val',dict(fps=60,kind=kind),sources.source_key)
        sources.attach(recorder)
        wait_for(lambda:recorder.status().written>=5)
        assert bool(service.latest().landmarks)==found
        sources.detach();data=finish(recorder)
        assert data['frames']>=5 and data['role']=='val'
        assert data['source']['kind']==kind and isinstance(service.mouse,VirtualMouse)
    finally:
        sources.detach()
        if recorder is not None:recorder.stop();assert recorder.wait(10)
        service.close();assert service.wait_closed(3)


def test_phone_camera_dialog_is_scrollable_and_closes_its_configuration(tmp_path,qt_application_owner):
    from rehand.application import ApplicationService
    from rehand.ui.camera_page import CameraPage
    store=SettingsStore(tmp_path/'settings.json')
    store.save(Settings(source='scrcpy',video_preset='manual',phone_fps=60,phone_resolution=(1920,1080)))
    sources=RecordingSources(Sources(Source()))
    screen=ScreenRect(0,0,1920,1080)
    service=ApplicationService(screen,VirtualMouse(screen),store=store,sources=sources,model_factory=Model)
    window=VideoRecordingWindow(service,sources,tmp_path/'videos');window.timer.stop()
    results=[]
    def inspect():
        dialog=next(w for w in qt_application_owner.topLevelWidgets() if isinstance(w,QDialog) and w.isVisible())
        results.append(bool(dialog.findChild(QScrollArea)))
        page=dialog.findChild(CameraPage)
        results.append(page.phone_fps.currentData()==60)
        results.append(not dialog.grab().isNull())
        dialog.accept()
    try:
        service.start();wait_for(lambda:service.latest().ready)
        QTimer.singleShot(50,inspect);window.camera()
        assert results==[True,True,True] and service._configuration_depth==0
    finally:window.close();assert service.wait_closed(3)
