import time

import numpy as np
from PySide6.QtCore import QTimer

from rehand.clock import monotonic
from rehand.hand.landmarker import AsyncHandLandmarker
from rehand.settings import Settings
from experiments.selective_redetection.smoke import SyntheticModel, SyntheticSources
from .service import CameraPair, RoleService


def make_pair(bounds):
    return CameraPair(*(RoleService(bounds,role,settings=Settings(),sources=SyntheticSources(),model_factory=SyntheticModel)
                        for role in ('camera','scrcpy')))


def check_window(application,window,phase=0):
    try:
        assert all(s.latest().ready and s.virtual is not None for s in window.pair.services)
        assert not window.grab().isNull()
        assert window.secondary_video.isVisible()
        if phase == 0:
            window.mode_selector.setCurrentIndex(0)
            window.task_selector.setCurrentIndex(2)
            QTimer.singleShot(400,lambda:check_window(application,window,1))
        else:
            assert all(s.mode == 'original' for s in window.pair.services)
            assert window.task_state.task == 'drag'
            window.close()
    except Exception:
        window.pair.close()
        application.exit(7)


def verify_models():
    models = []
    try:
        for _ in range(2):models.append(AsyncHandLandmarker())
        stamp = monotonic()
        for model in models:model.submit(np.zeros((64,64,3),np.uint8),stamp)
        deadline = monotonic()+5
        while any(m.latest() is None for m in models) and monotonic()<deadline:time.sleep(.01)
        assert all(m.latest() is not None and m.latest().source_timestamp == stamp for m in models)
    finally:
        for model in models:model.close()
        assert all(model.wait_closed(5) for model in models)
