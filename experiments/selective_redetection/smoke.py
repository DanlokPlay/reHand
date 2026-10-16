"""Synthetic, camera-free checks available to the standalone executable."""
import time
from types import SimpleNamespace

import numpy as np
from PySide6.QtCore import QTimer

from rehand.camera.models import CapturedFrame
from rehand.clock import monotonic
from rehand.hand.landmarker import LandmarkPacket, LandmarkedHand
from rehand.settings import Settings
from rehand.state import CameraStatus
from .live_model import LiveLandmarker
from .live_service import LiveService, MemorySettings
from .middle_pipeline import MiddlePipeline
from rehand.hand.cursor import AbsolutePalmMapper, ScreenRect
from .recovery import Decision


def open_hand():
    points = [(0.5,.72,0),(.43,.65,0),(.37,.58,0),(.32,.53,0),(.28,.48,0)]
    for x,base,tip in ((.40,.55,.30),(.48,.52,.26),(.56,.55,.31),(.64,.59,.38)):
        points.extend((x,base+(tip-base)*fraction,0) for fraction in (0,.4,.7,1))
    hand = SimpleNamespace(landmark=[SimpleNamespace(x=x,y=y,z=z) for x,y,z in points])
    category = SimpleNamespace(classification=[SimpleNamespace(label='Right',score=1)])
    return LandmarkedHand(hand,category,1)


class SyntheticModel:
    def __init__(self):
        self.packet = None
        self.closed = 0
        self.mode = 'original'

    def submit(self,frame,timestamp):
        self.packet = LandmarkPacket(timestamp,round(timestamp*1000),(open_hand(),),monotonic())

    def latest(self,after=-1):
        return self.packet if self.packet and self.packet.source_timestamp>after else None

    def set_mode(self,mode):
        self.mode = mode
        self.packet = None

    def quality_for(self,timestamp):
        return Decision(None,True,True)

    def close(self):
        self.closed += 1


class SyntheticSource:
    def __init__(self):
        self.status = CameraStatus(ready=True,device_name='Проверка без камеры',device_id='synthetic',width=640,height=360,fps=30)
        self.sequence = 0
        self.closed = False

    def open(self):
        return self.status

    def read_latest(self,after,timeout=.04):
        time.sleep(.03)
        self.sequence += 1
        frame = np.zeros((360,640,3),np.uint8)
        frame[:]=(42,49,58)
        return CapturedFrame(self.sequence,monotonic(),frame)

    def close(self):
        self.closed = True


class SyntheticSources:
    devices = ()

    def candidates(self,settings):
        return (SyntheticSource(),)

    def record(self,status):
        pass

    def formats(self,device_id):
        return ()


def make_service(bounds):
    return LiveService(bounds,store=MemorySettings(Settings()),sources=SyntheticSources(),model_factory=SyntheticModel)


def check_window(application,window,phase=0):
    try:
        assert window.service.latest().ready
        assert window.service.virtual is not None
        assert not window.grab().isNull()
        if phase == 0:
            window.mode_selector.setCurrentIndex(1)
            window.task_selector.setCurrentIndex(2)
            QTimer.singleShot(500,lambda:check_window(application,window,1))
        else:
            assert window.service.mode == 'trial'
            assert window.service.pipeline.trial
            assert window.task_state.task == 'drag'
            window.close()
    except Exception:
        window.service.close()
        application.exit(7)


def verify_model():
    model = LiveLandmarker()
    pipeline = MiddlePipeline(model, AbsolutePalmMapper(ScreenRect(0,0,1920,1080)))
    try:
        for mode in ('original','trial'):
            pipeline.set_mode(mode)
            assert model.mode == 'original'
            stamp = monotonic()
            model.submit(np.zeros((64,64,3),np.uint8),stamp)
            deadline = monotonic()+5
            while model.latest() is None and monotonic()<deadline:
                time.sleep(.01)
            result = model.latest()
            assert result is not None and result.source_timestamp == stamp
            assert not result.hands
    finally:
        pipeline.close()
        assert pipeline.wait_closed(5)
