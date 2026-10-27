"""Hardware-free checks also executed inside the separate packaged trial."""
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace as NS

import numpy as np
from PySide6.QtWidgets import QApplication

from ..hand.landmarker import AsyncHandLandmarker
from .dataset import DatasetSession,export_verified
from .window import TrainingWindow


def check_trial():
    app = QApplication.instance() or QApplication([])
    with TemporaryDirectory(prefix='rehand-review-smoke-') as folder:
        root = Path(folder)
        for i,role in enumerate(('train','val','test')):
            session = DatasetSession(root,role)
            frame = np.random.default_rng(i).integers(0,255,(240,320,3),np.uint8)
            points = np.array([[60+(j%5)*30,50+(j//5)*25] for j in range(21)])
            row = session.add(frame,1.,1,'unverified hint',points,provider='synthetic test')
            if i<2: session.review(0,row['keypoints'],'open')
        class Service:
            closed = False
            def latest(self): return NS(ready=False,frame=None,error='')
            def close(self): self.closed=True
        service = Service()
        window = TrainingWindow(service,root)
        try:
            window.refresh_sessions(session.folder)
            window.show();app.processEvents()
            assert window.session.data['role']=='test'
            assert not window.session.data['frames'][0]['reviewed']
            window.contact.setCurrentIndex(window.contact.findData('closed'))
            window.canvas.points[8][0] += 1
            window.edited();window.review()
            assert window.session.data['frames'][0]['reviewed']
            assert export_verified(root)==dict(train=1,val=1,test=1)
            assert not window.grab().isNull()
        finally:
            window.close();window.deleteLater();app.processEvents()
        assert service.closed
    model = AsyncHandLandmarker()
    try:
        model.submit(np.zeros((240,320,3),np.uint8),time.perf_counter())
        deadline = time.perf_counter()+8
        packet = model.latest()
        while packet is None and time.perf_counter()<deadline:
            time.sleep(.01)
            packet = model.latest()
        assert packet is not None and not packet.hands and packet.palm_motion is None
    finally:
        model.close();assert model.wait_closed(8)
