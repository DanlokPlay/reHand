"""Trial boundaries: latest-frame, generation, failure, geometry and isolation."""
import json
import io
import math
from pathlib import Path
import threading
import sys
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest

from tools.hamer_live_adapter import HamerLandmarker, hand_box, projected_hand
from tools.hamer_trial_app import HamerWindow, StartupProgress, trial_store
from tools.hamer_transport import HamerProcess
from .test_application import wait_for
from .test_application import Model, OPEN, build
from .test_native_ui import qt, preview_service


class Detector:
    closed = False
    def detect_for_video(self,image,stamp):
        return NS(hand_landmarks=[[NS(x=.2+i*.01,y=.3+i*.005) for i in range(21)]])
    def close(self):
        self.closed = True


class Process:
    def __init__(self,*args):
        self.calls = []
        self.entered, self.release = threading.Event(), threading.Event()
        self.abort_count = self.closed = 0
        self.error = None
    def infer(self,frame,box,right):
        self.calls.append((int(frame[0,0,0]),right))
        self.entered.set()
        assert self.release.wait(3)
        if self.error:
            raise self.error
        return dict(xy=[[float(frame[0,0,0]),12.]]*21,
                    inference_ms=42.,preparation_ms=3.,precision='test')
    def abort(self):
        self.abort_count += 1
        self.release.set()
    def close(self):
        self.closed += 1


def adapter(process):
    return HamerLandmarker('unused','unused',process_factory=lambda *args:process,
                          detector_factory=Detector)


def test_newest_frame_replaces_queue_without_changing_its_pixels():
    process = Process()
    model = adapter(process)
    try:
        model.submit(np.full((32,64,3),1,np.uint8),1.)
        assert process.entered.wait(1)
        model.submit(np.full((32,64,3),2,np.uint8),1.03)
        last = np.full((32,64,3),3,np.uint8)
        model.submit(last,1.06)
        last[:] = 99
        process.release.set()
        wait_for(lambda:model.latest() is not None and model.latest().source_timestamp==1.06)
        assert process.calls == [(1,True),(3,True)]
        assert model.latest().hands[0].landmarks.landmark[0].x == 3/64
        assert model.submit(last,1.02) == -1
    finally:
        model.close()
        assert model.wait_closed(2)
    assert process.closed == 1 and model.latest() is None


def test_reset_and_hand_switch_discard_inflight_result():
    process = Process()
    model = adapter(process)
    try:
        model.submit(np.ones((32,64,3),np.uint8),1.)
        assert process.entered.wait(1)
        model.set_hand(False)
        assert model.latest() is None
        model.submit(np.full((32,64,3),4,np.uint8),1.06)
        process.release.set()
        wait_for(lambda:model.latest() is not None)
        assert model.latest().source_timestamp == 1.06
        assert process.calls == [(1,True),(4,False)]
        assert model.latest().hands[0].handedness.classification[0].label == 'Left'
    finally:
        model.close()
        assert model.wait_closed(2)


def test_worker_error_is_fatal_visible_and_does_not_fallback_to_mp():
    process = Process()
    process.error = RuntimeError('GPU failed')
    process.release.set()
    model = adapter(process)
    try:
        model.submit(np.zeros((32,64,3),np.uint8),1.)
        wait_for(lambda:model._error is not None)
        assert not model.available
        with pytest.raises(RuntimeError,match='GPU failed'):
            model.latest()
        with pytest.raises(RuntimeError,match='GPU failed'):
            model.submit(np.zeros((32,64,3),np.uint8),1.1)
    finally:
        model.close()
        assert model.wait_closed(2)


def test_close_cancels_inflight_result_and_releases_process():
    process = Process()
    model = adapter(process)
    model.submit(np.ones((32,64,3),np.uint8),1.)
    assert process.entered.wait(1)
    model.close()
    assert model.wait_closed(2)
    assert process.abort_count == 1 and process.closed == 1
    assert model.latest() is None


def test_empty_detector_result_never_runs_hamer_or_retains_old_pose():
    class Empty(Detector):
        def detect_for_video(self,*args):
            return NS(hand_landmarks=[])
    process = Process()
    model = HamerLandmarker('unused','unused',process_factory=lambda *args:process,
                           detector_factory=Empty)
    try:
        model.submit(np.zeros((32,64,3),np.uint8),1.)
        wait_for(lambda:model.latest() is not None)
        assert model.latest().hands == () and not process.calls
    finally:
        model.close()
        assert model.wait_closed(2)


def test_projected_coordinates_keep_physical_edges_and_landmark_order():
    points = [[-10+i*20,30+i] for i in range(21)]
    hand = projected_hand(points,640,480,False)
    assert hand.landmarks.landmark[0].x == -10/640
    assert hand.landmarks.landmark[8].x == 150/640
    assert hand.landmarks.landmark[20].y == 50/480
    assert all(p.z==0 for p in hand.landmarks.landmark)
    assert hand.world_landmarks is None
    with pytest.raises(ValueError):
        projected_hand([[float('nan'),0]]*21,640,480,True)


def test_box_uses_same_nominal_padding_as_photo_comparison():
    points = [NS(x=.2+i*.01,y=.3+i*.005) for i in range(21)]
    np.testing.assert_allclose(hand_box(points,1280,720),[224,92,544,412],atol=1e-4)


def test_cpu_detector_warms_concurrently_with_cuda_process_loading():
    entered = threading.Event()
    class WarmDetector(Detector):
        def __init__(self): entered.set()
    process = Process()
    def process_factory(*args):
        assert entered.wait(1),'Detector warmup was serialized after CUDA startup'
        return process
    model = HamerLandmarker('unused','unused',process_factory=process_factory,
                           detector_factory=WarmDetector)
    model.close()
    assert model.wait_closed(2)


def test_initial_reset_reuses_warm_detector_but_later_reset_reacquires():
    created = []
    class CountDetector(Detector):
        def __init__(self): created.append(self)
    process = Process()
    process.release.set()
    model = HamerLandmarker('unused','unused',process_factory=lambda *args:process,
                           detector_factory=CountDetector)
    try:
        model.invalidate()
        model.submit(np.zeros((32,64,3),np.uint8),1.)
        wait_for(lambda:model.latest() is not None)
        assert len(created)==1 and not created[0].closed
        model.invalidate()
        model.submit(np.zeros((32,64,3),np.uint8),1.1)
        wait_for(lambda:model.latest() is not None)
        assert len(created)==2 and created[0].closed
    finally:
        model.close()
        assert model.wait_closed(2)


def test_failed_parallel_detector_initialization_releases_cuda_process():
    process = Process()
    class BrokenDetector(Detector):
        def detect_for_video(self,*args): raise ValueError('detector failed')
    with pytest.raises(ValueError,match='detector failed'):
        HamerLandmarker('unused','unused',process_factory=lambda *args:process,
                        detector_factory=BrokenDetector)
    assert process.closed==1


def test_trial_keeps_moving_cursor_when_minimized_and_another_window_is_active(qt,tmp_path):
    from PySide6.QtWidgets import QWidget
    from rehand.hand.landmarker import LandmarkPacket, LandmarkedHand
    class MovingModel(Model):
        last_profile = {}
        def submit(self,frame,timestamp):
            hand = OPEN.landmarks()
            for point in hand.landmark:
                point.x += .08*math.sin(timestamp*5)
            self.packet = LandmarkPacket(timestamp,round(timestamp*1000),
                (LandmarkedHand(hand,OPEN.category(),1.),))
    service,mouse = build(tmp_path,model_factory=MovingModel)
    window = HamerWindow(service,dict(right=True),tmp_path/'hand.json',register_hotkey=False)
    other = QWidget()
    try:
        window.show()
        service.start()
        wait_for(lambda:service.latest().ready)
        service.toggle()
        wait_for(lambda:len(mouse.moves)>3)
        before = len(mouse.moves)
        window.showMinimized()
        qt.processEvents()
        wait_for(lambda:len(mouse.moves)>before+3)
        assert service.latest().enabled
        before = len(mouse.moves)
        other.show()
        other.activateWindow()
        qt.processEvents()
        wait_for(lambda:len(mouse.moves)>before+3)
        assert service.latest().enabled and service._input_timing.active
    finally:
        other.close()
        window.close()
        assert service.wait_closed(3)


def test_trial_defaults_to_camera_and_keeps_separate_settings(tmp_path,monkeypatch):
    from rehand.settings import SettingsStore, Settings
    baseline = SettingsStore(tmp_path/'baseline.json')
    baseline.save(Settings(source='scrcpy',camera_id='camera:known'))
    original = baseline.path.read_bytes()
    monkeypatch.setattr('tools.hamer_trial_app.SettingsStore',
                        lambda *args:SettingsStore(*args) if args else baseline)
    trial = trial_store(tmp_path/'trial')
    assert trial.load().source == 'camera'
    assert trial.load().camera_id == 'camera:known'
    assert baseline.path.read_bytes() == original
    trial.save(Settings(source='scrcpy'))
    assert trial_store(tmp_path/'trial').load().source == 'scrcpy'


def test_trial_ui_labels_the_real_model_and_has_one_hand_setting(qt,tmp_path):
    service = preview_service(tmp_path)
    preferences = dict(right=True)
    # Preview fixture uses the baseline test model without trial diagnostics.
    if service.pipeline is not None:
        service.pipeline.landmarker.last_profile = {}
    window = HamerWindow(service,preferences,tmp_path/'hand.json',register_hotkey=False)
    try:
        window.show()
        window.refresh_state()
        assert 'HaMeR' in window.windowTitle()
        assert 'Источник точек: HaMeR' in window.control_page.metrics.toolTip()
        assert window.hand_selector.count() == 2
        window.hand_selector.setCurrentIndex(1)
        assert json.loads((tmp_path/'hand.json').read_text()) == dict(right=False)
        assert not service.settings.source == 'scrcpy'
    finally:
        window.close()


def test_loading_displays_current_model_stage_instead_of_missing_hand(qt,tmp_path):
    from dataclasses import replace
    service = preview_service(tmp_path)
    service.snapshot = replace(service.snapshot,ready=False,landmarks=())
    progress = StartupProgress()
    progress.update(dict(stage='weights'))
    window = HamerWindow(service,dict(right=True),tmp_path/'hand.json',startup=progress,
                         register_hotkey=False)
    try:
        window.refresh_state()
        assert window.status.text()=='Загрузка HaMeR'
        assert 'Загрузка весов' in window.control_page.metrics.text()
    finally:
        window.close()


def test_main_exits_cleanly_after_qt_deletes_closed_window(qt,tmp_path,monkeypatch):
    from PySide6.QtCore import QTimer
    from shiboken6 import isValid
    from tools import hamer_trial_app as app
    service = preview_service(tmp_path)
    windows,waits = [],[]
    original_wait = service.wait_closed
    def wait_closed(*args,**kwargs):
        waits.append(True)
        return original_wait(*args,**kwargs)
    def window_factory(*args,**kwargs):
        kwargs['register_hotkey'] = False
        window = HamerWindow(*args,**kwargs)
        windows.append(window)
        return window
    def start():
        QTimer.singleShot(0,windows[0].close)
    config = tmp_path/'runtime.json'
    config.write_text('{}','utf8')
    monkeypatch.setattr(app.sys,'argv',['hamer_trial','--no-input','--config',str(config)])
    monkeypatch.setattr(app,'get_monitors',lambda:[NS(x=0,y=0,width=1920,height=1080,is_primary=True)])
    monkeypatch.setattr(app,'trial_store',lambda:service.store)
    monkeypatch.setattr(app,'ApplicationService',lambda *args,**kwargs:service)
    monkeypatch.setattr(app,'HamerWindow',window_factory)
    monkeypatch.setattr(service,'start',start)
    monkeypatch.setattr(service,'wait_closed',wait_closed)

    assert app.main() == 0
    assert len(windows)==1 and not isValid(windows[0])
    assert service.closed and waits


def worker_config(tmp_path,code):
    worker = tmp_path/'worker.py'
    worker.write_text(code,'utf8')
    config = tmp_path/'runtime.json'
    config.write_text(json.dumps(dict(python=sys.executable,worker='worker.py')),'utf8')
    return config


def test_real_subprocess_receives_shared_pixels_and_keeps_request_order(tmp_path):
    config = worker_config(tmp_path,'''import json,sys
from multiprocessing.shared_memory import SharedMemory
print(json.dumps(dict(kind='ready')),flush=True)
for line in sys.stdin:
    r=json.loads(line)
    memory=SharedMemory(name=r['memory'])
    pixel=int(memory.buf[0])
    memory.close()
    print(json.dumps(dict(kind='result',id=r['id'],pixel=pixel,right=r['right'])),flush=True)
''')
    process = HamerProcess(config,tmp_path/'worker.log')
    child = process._process
    try:
        for number,right in ((23,True),(97,False)):
            result = process.infer(np.full((16,32,3),number,np.uint8),[0,0,32,32],right)
            assert result['pixel']==number and result['right'] is right
        assert result['id'] == 2
    finally:
        process.close()
    assert child.poll() is not None
    process.close()


def test_startup_progress_is_reported_without_replacing_ready_response(tmp_path):
    config = worker_config(tmp_path,'''import json,sys
print(json.dumps(dict(kind='progress',stage='libraries',elapsed_ms=5)),flush=True)
print(json.dumps(dict(kind='progress',stage='weights',elapsed_ms=8)),flush=True)
print(json.dumps(dict(kind='ready')),flush=True)
for line in sys.stdin: pass
''')
    progress = []
    process = HamerProcess(config,tmp_path/'worker.log',progress_callback=progress.append)
    try:
        assert process.ready['kind']=='ready'
        assert [r['stage'] for r in progress]==['libraries','weights']
    finally:
        process.close()


@pytest.mark.parametrize('fail',[False,True])
def test_cuda_worker_holds_background_timing_policy_and_releases_on_exit(tmp_path,monkeypatch,fail):
    from tools import hamer_worker
    import rehand.windows_timing as policy
    calls = []
    class Timing:
        def __init__(self,*,prioritize):
            assert prioritize
            self.active = False
            self.priority_applied = self._period = True
            self._saved = object()
        def set_active(self,active):
            self.active = active
            calls.append(('active',active))
        def close(self): calls.append(('close',))
    class Engine:
        precision = 'test'
        def __init__(self,config,progress):
            assert calls==[('active',True)]
            progress('weights')
            if fail: raise RuntimeError('load failed')
    config = tmp_path/'runtime.json'
    config.write_text('{}','utf8')
    output = io.StringIO()
    monkeypatch.setattr(policy,'InputTiming',Timing)
    monkeypatch.setitem(sys.modules,'hamer_inference',NS(HamerInference=Engine))
    monkeypatch.setattr(sys,'argv',['worker','--config',str(config)])
    monkeypatch.setattr(sys,'stdin',io.StringIO('{"kind":"close"}\n'))
    monkeypatch.setattr(sys,'stdout',output)
    monkeypatch.setattr(sys,'stderr',io.StringIO())
    assert hamer_worker.main()==int(fail)
    messages = [json.loads(line) for line in output.getvalue().splitlines()]
    assert calls==[('active',True),('close',)]
    assert messages[-1]['kind']==('error' if fail else 'ready')
    if not fail:
        assert messages[-1]['timing']['priority_applied']
        assert messages[-1]['timing']['power_override']


def test_cancelling_startup_terminates_unready_child(tmp_path,monkeypatch):
    from tools import hamer_transport
    config = worker_config(tmp_path,'import time\ntime.sleep(60)\n')
    canceled = threading.Event()
    children = []
    real_popen = hamer_transport.subprocess.Popen
    def launch(*args,**kwargs):
        child = real_popen(*args,**kwargs)
        children.append(child)
        return child
    monkeypatch.setattr(hamer_transport.subprocess,'Popen',launch)
    timer = threading.Timer(.1,canceled.set)
    timer.start()
    started = time.perf_counter()
    try:
        with pytest.raises(RuntimeError,match='отменён'):
            HamerProcess(config,tmp_path/'worker.log',cancel_event=canceled)
    finally:
        timer.join()
    assert time.perf_counter()-started<3
    assert len(children)==1 and children[0].poll() is not None


@pytest.mark.skipif(sys.platform!='win32',reason='Windows worker process-tree lifetime')
def test_close_terminates_descendant_python_in_windows_job(tmp_path):
    import win32api
    import win32con
    import win32event
    config = worker_config(tmp_path,'''import json,subprocess,sys,time
child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'],
                       creationflags=subprocess.CREATE_NO_WINDOW)
print(json.dumps(dict(kind='ready',child_pid=child.pid)),flush=True)
for line in sys.stdin: pass
''')
    process = HamerProcess(config,tmp_path/'worker.log')
    handle = win32api.OpenProcess(win32con.SYNCHRONIZE,False,process.ready['child_pid'])
    try:
        assert win32event.WaitForSingleObject(handle,0)==win32event.WAIT_TIMEOUT
        process.close()
        assert win32event.WaitForSingleObject(handle,2000)==win32event.WAIT_OBJECT_0
    finally:
        process.close()
        handle.Close()


def test_pipe_flush_error_after_termination_still_releases_memory_and_log():
    released = []
    class BrokenPipe:
        def close(self): raise OSError(22,'Invalid argument')
    class Memory:
        def close(self): released.append('memory_closed')
        def unlink(self): released.append('memory_unlinked')
    process = object.__new__(HamerProcess)
    process._closed = False
    process._job = None
    process._process = NS(poll=lambda:0,wait=lambda **kw:0,
                          stdin=BrokenPipe(),stdout=BrokenPipe())
    process._memory = Memory()
    process._log = io.StringIO()
    process.close()
    assert released==['memory_closed','memory_unlinked']
    assert process._log.closed
    process.close()
