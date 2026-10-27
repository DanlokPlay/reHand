"""Packaged baseline checks without a camera or operating-system input."""
import os
from pathlib import Path
import time
from fractions import Fraction

import av
import numpy as np
from PySide6.QtWidgets import QApplication

from .camera.phone_video import H264Decoder
from .clock import monotonic
from .hand.cursor import ScreenRect
from .hand.gestures import observe_gestures
from .hand.landmarker import AsyncHandLandmarker
from .settings import Settings
from .ui.widgets import CursorScreen


def run():
    from types import SimpleNamespace as NS
    application = QApplication.instance() or QApplication([])
    screen = CursorScreen(ScreenRect(0,0,1920,1080))
    screen.resize(320,180)
    screen.present((960,540))
    if screen.grab().isNull():
        raise RuntimeError('Интерфейс не отрисовался')
    encoder = av.CodecContext.create('libx264','w')
    encoder.width,encoder.height,encoder.pix_fmt = 320,240,'yuv420p'
    encoder.time_base = Fraction(1,30)
    encoder.options = {'preset':'ultrafast','tune':'zerolatency','bf':'0'}
    encoded = []
    for index in range(3):
        frame = av.VideoFrame.from_ndarray(np.full((240,320,3),index*50,np.uint8),format='bgr24')
        frame.pts = index
        encoded.extend(encoder.encode(frame))
    encoded.extend(encoder.encode(None))
    decoder = H264Decoder()
    decoded = decoder.feed(b''.join(bytes(packet) for packet in encoded),monotonic())
    decoded.extend(decoder.finish(monotonic()))
    if len(decoded)!=3 or any(frame.image.shape!=(240,320,3) for frame in decoded):
        raise RuntimeError('Декодер телефона не прошёл проверку')
    model = AsyncHandLandmarker()
    try:
        if model.region_tracking or model._region_landmarker is not None or hasattr(model,'addons'):
            raise RuntimeError('Запущен экспериментальный путь распознавания')
        model.submit(np.zeros((720,1280,3),np.uint8),monotonic())
        deadline = monotonic()+5
        while model.latest() is None and monotonic()<deadline:
            time.sleep(.01)
        if model.latest() is None or model.last_profile.get('region')!=(0,0,1280,720):
            raise RuntimeError('MediaPipe не обработала полный кадр')
    finally:
        model.close()
        if not model.wait_closed(5):
            raise RuntimeError('Рабочий поток не остановился')
    settings = Settings.from_dict({'hand_refiner':True,'finger_flow':True})
    if hasattr(settings,'hand_refiner') or hasattr(settings,'finger_flow'):
        raise RuntimeError('Старые настройки включают надстройки')
    points = [NS(x=.4+.01*i,y=.5,z=0.) for i in range(21)]
    points[0],points[4],points[8] = NS(x=.5,y=.8,z=0.),NS(x=.45,y=.4,z=-.1),NS(x=.46,y=.4,z=.8)
    hand = NS(landmark=points)
    if not observe_gestures(hand,frame_aspect=4/3,visible_contact=True).pinch_pressed:
        raise RuntimeError('Касание не распознано')
    points[8] = NS(x=.7,y=.4,z=.8)
    opened = observe_gestures(hand,frame_aspect=4/3,visible_contact=True,already_pressed=True,dragging=True)
    if opened.pinch_pressed or not opened.pinch_released:
        raise RuntimeError('Раскрытие не распознано')
    result = os.environ.get('REHAND_SMOKE_RESULT')
    if result:
        Path(result).write_text('Clean MediaPipe VIDEO, full frame, Qt, H.264, visible contact/opening, legacy settings ignored: OK',encoding='utf8')
    return 0
