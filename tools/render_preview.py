"""Render the actual window with synthetic data, without a camera or OS input."""
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')

from dataclasses import replace
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import cv2
import numpy as np
from PySide6.QtGui import QFont,QFontDatabase
from PySide6.QtWidgets import QApplication

from rehand.ui.main_window import MainWindow
from rehand.camera.models import CameraDevice, CameraFormat
from tests.test_native_ui import preview_service


def main():
    application = QApplication.instance() or QApplication([])
    QFontDatabase.addApplicationFont(str(Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts/segoeui.ttf'))
    application.setFont(QFont('Segoe UI',10))
    output = ROOT/'docs/images/main-window.png'
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory() as folder:
        service = preview_service(Path(folder))
        service.sources.devices = (CameraDevice('demo:webcam', 0, cv2.CAP_MSMF, 'Веб-камера'),)
        service.sources.formats = lambda _: (CameraFormat(640,480,30), CameraFormat(1280,720,30))
        service.settings = replace(service.settings,camera_id='demo:webcam')
        frame = np.zeros((480,640,3),np.uint8)
        frame[:]=(42,34,26)
        for x in range(0,640,40): cv2.line(frame,(x,0),(x,479),(53,46,37),1)
        for y in range(0,480,40): cv2.line(frame,(0,y),(639,y),(53,46,37),1)
        cv2.putText(frame,'DEMO / NO CAMERA',(24,38),cv2.FONT_HERSHEY_SIMPLEX,.6,(150,145,135),1,cv2.LINE_AA)
        # The production preview mirrors the camera image.
        frame = cv2.flip(frame,1)
        frame.flags.writeable = False
        service.snapshot = replace(service.snapshot,frame=frame,full_frame=frame,
            source_name='Демонстрационный кадр',source_size=(640,480),
            recognition_hint='Демонстрация интерфейса',pinch_available=True,hand_size_pixels=140)
        window = MainWindow(service,register_hotkey=False)
        try:
            window.resize(1180,820)
            window.show()
            application.processEvents()
            window.refresh_state()
            assert window.grab().save(str(output))
            preview = service.snapshot
            window.show_settings()
            service.snapshot = preview
            window.refresh_state()
            window.settings_dialog.resize(1000,820)
            application.processEvents()
            settings_output = output.with_name('settings-window.png')
            assert window.settings_dialog.grab().save(str(settings_output))
        finally:
            window.close()
            service.wait_closed(3)
            service._settings_writer.shutdown(wait=True)
    print(output)
    print(settings_output)


if __name__ == '__main__': main()
