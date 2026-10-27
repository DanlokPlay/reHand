"""One bounded writer and same-image prelabels, with no operating-system input."""
from concurrent.futures import ThreadPoolExecutor
import threading
from types import SimpleNamespace as NS

import cv2
import mediapipe as mp
import numpy as np

from ..hand.landmarker import DEFAULT_HAND_MODEL


class CaptureOnlyModel:
    """The camera service needs no live gesture inference in the annotation tool."""
    def submit(self,frame,at): pass
    def latest(self,after=None): return None
    def close(self): pass


class DataRecorder:
    def __init__(self):
        self.executor = ThreadPoolExecutor(max_workers=1,thread_name_prefix='training-capture')
        self.lock = threading.Lock()
        self.pending = 0
        self.model = None
        self.error = ''
        self.closed = False

    def submit(self,session,frame,at,sequence,phase):
        with self.lock:
            if self.pending>=3:
                session.data['dropped_samples'] += 1
                return False
            self.pending += 1
        self.executor.submit(self._write,session,frame.copy(),at,sequence,phase)
        return True

    def _write(self,session,frame,at,sequence,phase):
        xy,provider = None,'none'
        try:
            if self.model is None:
                options = mp.tasks.vision.HandLandmarkerOptions(
                    base_options=mp.tasks.BaseOptions(model_asset_path=str(DEFAULT_HAND_MODEL)),num_hands=1)
                self.model = mp.tasks.vision.HandLandmarker.create_from_options(options)
            result = self.model.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)))
            if result.hand_landmarks:
                hand = NS(landmark=result.hand_landmarks[0])
                provider = 'MediaPipe draft'
                h,w = frame.shape[:2]
                xy = np.array([(p.x*w,p.y*h) for p in hand.landmark])
        except Exception as error:
            self.error = 'Подсказки недоступны: '+str(error)
        try:
            # An annotation model failing must not erase the hard examples.
            session.add(frame,at,sequence,phase,xy,provider=provider)
        except Exception as error:
            self.error = 'Ошибка сохранения: '+str(error)
        finally:
            with self.lock: self.pending -= 1

    def finish(self):
        if self.closed: return
        self.closed = True
        def close():
            if self.model is not None: self.model.close()
        self.executor.submit(close)
        self.executor.shutdown(wait=True)
