"""Real HaMeR/Qt background check using saved pixels and a virtual mouse only."""
from __future__ import annotations

import argparse
from collections import Counter
import ctypes
from ctypes import wintypes
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time

import cv2
import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from shiboken6 import isValid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rehand.application import ApplicationService
from rehand.camera.models import CapturedFrame
from rehand.clock import monotonic
from rehand.hand.cursor import ScreenRect
from rehand.settings import Settings, SettingsStore
from rehand.state import CameraStatus
from rehand.virtual_mouse import VirtualMouse
from tools.hamer_live_adapter import HamerLandmarker
from tools.hamer_trial_app import HamerWindow


class RecordedSource:
    def __init__(self,image):
        self.image = image
        self.sequence = 0
        self.started = monotonic()
        self.stopped = threading.Event()
        self.status = CameraStatus(ready=True,device_id='saved',device_name='Saved frame · no camera',
                                  width=image.shape[1],height=image.shape[0],fps=30)
    def open(self):
        return self.status
    def read_latest(self,*args,**kwargs):
        if self.stopped.wait(1/30):
            return None
        self.sequence += 1
        # A stationary image legitimately settles inside the cursor deadzone.
        # Translate saved pixels to test continuing cursor motion in each phase.
        dx = round(45*math.sin((monotonic()-self.started)*math.pi))
        image = cv2.warpAffine(self.image,np.float32([[1,0,dx],[0,1,0]]),
                               (self.image.shape[1],self.image.shape[0]))
        return CapturedFrame(self.sequence,monotonic(),image)
    def close(self):
        self.stopped.set()


class RecordedSources:
    devices = ()
    def __init__(self,source): self.source = source
    def candidates(self,settings): return (self.source,)
    def record(self,status): pass
    def formats(self,device_id): return ()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--seconds',type=float,default=4.)
    parser.add_argument('--cover',action='store_true')
    parser.add_argument('--image',type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text('utf8'))
    image = cv2.imdecode(np.fromfile(args.image or config['self_check_sample']['image'],np.uint8),cv2.IMREAD_COLOR)
    if image is None: raise ValueError('Saved image missing')
    args.out.parent.mkdir(parents=True,exist_ok=True)
    application = QApplication.instance() or QApplication(sys.argv)
    screen = ScreenRect(0,0,1920,1080)
    phase = ['loading']
    moves = Counter()
    user32 = ctypes.WinDLL('user32') if os.name=='nt' else None
    if user32 is not None:
        user32.GetForegroundWindow.restype = wintypes.HWND
        user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND,ctypes.POINTER(wintypes.DWORD)]
    def foreground_pid():
        if user32 is None: return os.getpid()
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(user32.GetForegroundWindow(),ctypes.byref(pid))
        return pid.value
    class Mouse(VirtualMouse):
        def move_to(self,*args):
            moves[phase[0]] += 1
            if foreground_pid()!=os.getpid(): moves[phase[0]+'|background'] += 1
            return super().move_to(*args)
    temporary = tempfile.TemporaryDirectory(prefix='reHand-window-check-')
    store = SettingsStore(Path(temporary.name)/'settings.json')
    store.save(Settings())
    factory = lambda:HamerLandmarker(args.config,args.out.with_suffix('.worker.log'))
    service = ApplicationService(screen,Mouse(screen),store=store,
        sources=RecordedSources(RecordedSource(image)),model_factory=factory,visible_contact=True)
    window = HamerWindow(service,dict(right=True),Path(temporary.name)/'hand.json',register_hotkey=False)
    phases = ['foreground','minimized','restored']+(['covered','restored_after_cover'] if args.cover else [])
    samples,periods,errors = [],{},[]
    stop = threading.Event()
    started = monotonic()
    def sample():
        after = -1.
        while not stop.wait(.005):
            pipeline = service.pipeline
            if pipeline is None: continue
            model = pipeline.landmarker
            with model._condition:
                packet = model.latest(after)
                if packet is None: continue
                after = packet.source_timestamp
                profile = dict(model.last_profile)
            samples.append(dict(phase=phase[0],hands=len(packet.hands),
                age_ms=1000*(packet.completed_at-packet.source_timestamp),profile=profile,
                enabled=service.latest().enabled,tracking=service.latest().tracking,
                v_waiting=pipeline.controller.v_waiting_for_release,
                pinch_phase=pipeline.controller.pinch_state.value,
                gesture=pipeline.controller.state.current_gesture,
                foreground_pid=foreground_pid(),own_pid=os.getpid(),
                runtime_error=service.runtime.error if service.runtime else ''))
    sampler = threading.Thread(target=sample,daemon=True)
    sampler.start()
    child = [None]
    index = [-1]
    def next_phase():
        index[0] += 1
        if index[0]>=len(phases):
            window.close()
            return
        stage = phases[index[0]]
        phase[0] = stage
        periods[stage] = monotonic()
        if stage=='minimized': window.showMinimized()
        else:
            window.showNormal()
            window.raise_()
            window.activateWindow()
        if stage=='covered':
            child[0] = subprocess.Popen([sys.executable,str(ROOT/'tools/hamer_focus_cover.py'),
                                        '--seconds',str(args.seconds+.5)],
                                       creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        QTimer.singleShot(round(args.seconds*1000),next_phase)
    def wait_ready():
        state = service.latest()
        if state.error or monotonic()-started>120:
            errors.append(state.error or 'Startup timeout')
            window.close()
        elif state.ready and state.landmarks:
            service.toggle()
            next_phase()
        else:
            QTimer.singleShot(50,wait_ready)
    window.show()
    service.start()
    QTimer.singleShot(50,wait_ready)
    try:
        application.exec()
    finally:
        stop.set()
        sampler.join(2)
        if isValid(window): window.close()
        service.close()
        service.wait_closed(10)
        if child[0] is not None and child[0].poll() is None:
            child[0].terminate()
            child[0].wait(5)
        temporary.cleanup()
    summary = {}
    for stage in phases:
        selected = [r for r in samples if r['phase']==stage and r['hands']]
        ages = [r['age_ms'] for r in selected]
        summary[stage] = dict(results=len(selected),moves=moves[stage],
            background_moves=moves[stage+'|background'],
            foreign_foreground_results=sum(r['foreground_pid']!=os.getpid() for r in selected),
            age_median_ms=float(np.median(ages)) if ages else None,
            age_p95_ms=float(np.percentile(ages,95)) if ages else None,
            within_90ms=sum(age<=90 for age in ages),
            enabled_samples=sum(r['enabled'] for r in selected))
    result = dict(camera_opened=False,os_mouse_used=False,
                  saved_image_translation=True,
                  startup_to_first_hand_seconds=(periods[phases[0]]-started) if periods else None,
                  startup_profile=service.pipeline.landmarker.startup_profile if service.pipeline else None,
                  phases=summary,errors=errors,samples=samples)
    args.out.write_text(json.dumps(result,indent=2),'utf8')
    print(json.dumps({k:v for k,v in result.items() if k!='samples'},indent=2),flush=True)
    return int(bool(errors))


if __name__=='__main__': raise SystemExit(main())
