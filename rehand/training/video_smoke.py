"""Exercise actual H.264 output and the recorder window without camera or mouse."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS

import av
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont,QFontDatabase
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from ..camera.models import CapturedFrame
from ..presentation import Snapshot
from ..settings import Settings
from .video_recorder import VideoRecording
from .video_sources import RecordingSources
from .video_window import VideoRecordingWindow


def check(render_to=None):
    app=QApplication.instance() or QApplication([])
    font=Path('C:/Windows/Fonts/segoeui.ttf')
    if font.exists():QFontDatabase.addApplicationFont(str(font))
    app.setFont(QFont('Segoe UI',10))
    with TemporaryDirectory(prefix='rehand-video-smoke-') as folder:
        image=np.full((480,640,3),(35,30,25),np.uint8)
        xy=[(.5,.85)]+[(.25+i*.12,.65-j*.1) for i in range(5) for j in range(4)]
        class Service:
            settings=Settings()
            closed=False
            def latest(self):return Snapshot(ready=True,frame=image,full_frame=image,source_size=(640,480),
                frame_sequence=20,frame_timestamp=1.3,source_name='Демонстрация · камера не подключалась',
                landmarks=tuple(xy),camera_fps=60,model_fps=30,observation_age_ms=15)
            def close(self):self.closed=True
        service=Service();sources=RecordingSources(NS());sources.source_key='synthetic'
        window=VideoRecordingWindow(service,sources,folder,
            recorder_factory=lambda *args:VideoRecording(*args,clock=lambda:0,queue_size=64))
        try:
            window.timer.stop();window.show();window.activateWindow();app.processEvents()
            window.toggle_recording()
            for i in range(60):sources.received(CapturedFrame(i,1+i/60,image),'synthetic')
            QTest.keyClick(window,Qt.Key_Space);app.processEvents()
            assert window.recording.status().active and window.recording.status().markers==1
            window.stop_recording();assert window.recording.wait(10);window.tick();app.processEvents()
            data=json.loads((window.recording.folder/'session.json').read_text('utf8'))
            assert data['status']=='complete' and data['frames']==60
            assert abs(data['measured_fps']-60)<1e-6 and len(data['markers'])==1
            with av.open(str(window.recording.folder/'video.mp4')) as video:
                assert sum(1 for _ in video.decode(video=0))==60
            if render_to:
                window.status.setText('Демонстрационная запись · без камеры и ввода Windows')
                assert window.grab().save(str(render_to))
        finally:
            window.close();window.deleteLater();app.processEvents()
            if window.recording is not None:assert window.recording.wait(10)
        assert service.closed
    print('Video recorder smoke: OK')
