"""One latest-frame worker; mode switches revoke in-flight measurements."""
from types import SimpleNamespace

import cv2
import mediapipe as mp
import numpy as np

from rehand.hand.landmarker import AsyncHandLandmarker
from .recovery import Decision, SelectiveRecovery


class LiveLandmarker(AsyncHandLandmarker):
    def __init__(self, **kwargs):
        self.mode = 'original'
        self.mode_epoch = 0
        self.qualities = {}
        self.options_kwargs = dict(kwargs)
        self.options_kwargs.pop('result_callback', None)
        super().__init__(**kwargs)

    def _create_model(self, mode):
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=getattr(mp.tasks.vision.RunningMode,mode),num_hands=1,
            min_hand_detection_confidence=self.options_kwargs.get('minimum_detection_confidence',.45),
            min_hand_presence_confidence=self.options_kwargs.get('minimum_presence_confidence',.45),
            min_tracking_confidence=self.options_kwargs.get('minimum_tracking_confidence',.42))
        return mp.tasks.vision.HandLandmarker.create_from_options(options)

    def set_mode(self, mode):
        if mode not in ('original','trial'):
            raise ValueError(mode)
        with self._condition:
            self.mode = mode
            self.mode_epoch += 1
            self._latest = self._queued = None
            self._pending.clear()
            self._pending_order.clear()
            self._error = None
            self.qualities.clear()
            self._condition.notify_all()

    def quality_for(self, timestamp):
        with self._lock:
            return self.qualities.get(timestamp,Decision(None,False,False,reason='unavailable'))

    def _run(self):
        active_epoch = 0
        recovery = SelectiveRecovery()
        independent_model = None
        try:
            while True:
                with self._condition:
                    self._condition.wait_for(lambda:self._closing or self._queued is not None)
                    if self._closing:
                        return
                    frame,source,stamp = self._queued
                    self._queued = None
                    epoch,mode = self.mode_epoch,self.mode
                try:
                    if epoch != active_epoch:
                        # Both models belong exclusively to this inference thread.
                        previous = self._landmarker
                        self._landmarker = None
                        if previous is not None:
                            previous.close()
                        self._landmarker = self._create_model('VIDEO')
                        recovery.reset()
                        active_epoch = epoch
                    rgb = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
                    image = mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb)
                    result = self._landmarker.detect_for_video(image,stamp)
                    quality = Decision(None,True,True)
                    if mode == 'trial':
                        fresh_result = [None]
                        def redetect():
                            nonlocal independent_model
                            if independent_model is None:
                                independent_model = self._create_model('IMAGE')
                            fresh_result[0] = independent_model.detect(image)
                            return self._points(fresh_result[0])
                        quality = recovery.update(self._points(result),source,
                            (frame.shape[1],frame.shape[0]),redetect)
                        if not quality.palm_valid or quality.points is None:
                            result = SimpleNamespace(hand_landmarks=[],handedness=[])
                        elif quality.reason in ('image_correction','reacquired'):
                            result = fresh_result[0]
                    with self._condition:
                        if self._closing or epoch != self.mode_epoch:
                            self._pending.pop(stamp,None)
                            if stamp in self._pending_order:
                                self._pending_order.remove(stamp)
                            continue
                        self.qualities[source] = quality
                        while len(self.qualities)>32:
                            del self.qualities[next(iter(self.qualities))]
                        self._on_result(result,None,stamp)
                except Exception as error:
                    with self._condition:
                        if epoch == self.mode_epoch and not self._closing:
                            self._error = error
                        self._pending.pop(stamp,None)
                        if stamp in self._pending_order:
                            self._pending_order.remove(stamp)
        finally:
            try:
                if independent_model is not None:
                    independent_model.close()
            finally:
                try:
                    if self._landmarker is not None:
                        self._landmarker.close()
                finally:
                    self._landmarker = None
                    self._closed_event.set()

    @staticmethod
    def _points(result):
        hands = getattr(result,'hand_landmarks',())
        return np.asarray([[p.x,p.y,p.z] for p in hands[0]]) if hands else None
