"""Latest-frame HaMeR adapter with the existing landmarker contract."""
from __future__ import annotations

import math
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace as NS

import cv2
import mediapipe as mp
import numpy as np

from rehand.clock import monotonic
from rehand.hand.landmarker import DEFAULT_HAND_MODEL, LandmarkedHand, LandmarkPacket
from tools.hamer_transport import HamerProcess


def hand_box(points, width, height):
    xy = np.asarray([(p.x*width, p.y*height) for p in points], np.float32)
    if xy.shape != (21, 2) or not np.isfinite(xy).all():
        return None
    low, high = xy.min(0), xy.max(0)
    center = (low+high)*.5
    side = max(32., float(np.max(high-low))*1.25)
    if side > 2*max(width,height):
        return None
    return np.r_[center-side/2, center+side/2]


def projected_hand(xy, width, height, right):
    xy = np.asarray(xy, np.float64)
    if xy.shape != (21,2) or not np.isfinite(xy).all():
        raise ValueError('Некорректные точки HaMeR')
    # Same 2D contact semantics as the completed offline comparison. Model depth
    # is not confused with MediaPipe's width-normalized image z coordinate.
    points = [NS(x=float(x/width),y=float(y/height),z=0.) for x,y in xy]
    return LandmarkedHand(NS(landmark=points),
                          NS(classification=[NS(label='Right' if right else 'Left',score=1.)]),
                          1., None)


class HamerLandmarker:
    allow_partial_palm = True
    require_measured_drag_release = True
    preserve_drag_on_finger_loss = True
    owns_frame_resize = True

    def __init__(self, config_path, log_path, *, right=True,
                 process_factory=HamerProcess, detector_factory=None, cancel_event=None,
                 startup_callback=None):
        started = monotonic()
        self._condition = threading.Condition(threading.RLock())
        self._queued = self._latest = self._error = None
        self._generation = 0
        self._last_input_at = -math.inf
        self._closing = False
        self._closed_event = threading.Event()
        self._right = bool(right)
        self.last_profile = {}
        self._detector_factory = detector_factory or self._make_detector
        self._initial_detector = None
        self._process = None
        options = dict(cancel_event=cancel_event) if cancel_event is not None else {}
        if startup_callback is not None:
            options['progress_callback'] = startup_callback
        # CPU detector setup and CUDA/Python loading have independent resources.
        # Do them concurrently rather than delaying the first frame twice.
        initializer = ThreadPoolExecutor(max_workers=1,thread_name_prefix='hamer-detector-init')
        detector_future = initializer.submit(self._warm_detector)
        try:
            self._process = process_factory(config_path, log_path,**options)
            self._initial_detector = detector_future.result()
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError('Запуск HaMeR отменён')
        except Exception:
            if self._process is not None:
                self._process.close()
            try:
                detector_future.result().close()
            except Exception:
                pass
            raise
        finally:
            initializer.shutdown(wait=True)
        self.startup_profile = dict(total_ms=1000*(monotonic()-started),
                                    worker=getattr(self._process,'ready',{}))
        if startup_callback is not None:
            startup_callback(dict(kind='progress',stage='ready',elapsed_ms=self.startup_profile['total_ms']))
        self._worker = threading.Thread(target=self._run, name='hamer-latest-frame', daemon=True)
        self._worker.start()

    def _warm_detector(self):
        detector = self._detector_factory()
        try:
            dummy = mp.Image(image_format=mp.ImageFormat.SRGB,data=np.zeros((128,128,3),np.uint8))
            detector.detect_for_video(dummy,0)
            return detector
        except Exception:
            detector.close()
            raise

    @staticmethod
    def _make_detector():
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(DEFAULT_HAND_MODEL)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO, num_hands=1,
            min_hand_detection_confidence=.45, min_hand_presence_confidence=.45,
            min_tracking_confidence=.42)
        return mp.tasks.vision.HandLandmarker.create_from_options(options)

    @property
    def available(self):
        return not self._closing and self._error is None

    def set_hand(self, right):
        with self._condition:
            self._right = bool(right)
            self.invalidate()

    def submit(self, bgr_frame, source_timestamp):
        at = float(source_timestamp)
        if not math.isfinite(at):
            raise ValueError('Некорректное время кадра')
        with self._condition:
            if self._closing:
                return -1
            self._raise_error()
            if at <= self._last_input_at:
                return -1
            self._last_input_at = at
            self._queued = (bgr_frame.copy(), at, self._generation, self._right)
            self._condition.notify()
        return int(round(at*1000))

    def _raise_error(self):
        if self._error is not None:
            raise RuntimeError(f'HaMeR: {self._error}') from self._error

    def _run(self):
        detector, detector_generation, last_stamp = self._initial_detector, 0, 0
        try:
            while True:
                with self._condition:
                    self._condition.wait_for(lambda:self._closing or self._queued is not None)
                    if self._closing:
                        return
                    frame, at, generation, right = self._queued
                    self._queued = None
                if detector_generation != generation:
                    # A reset before the first real frame must not destroy the
                    # already warmed, otherwise unused detector graph.
                    if last_stamp != 0 and detector is not None:
                        detector.close()
                        detector = self._detector_factory()
                    detector_generation = generation
                started = monotonic()
                height,width = frame.shape[:2]
                scale = min(1.,1920/max(height,width))
                if scale < 1:
                    frame = cv2.resize(frame,(round(width*scale),round(height*scale)),interpolation=cv2.INTER_AREA)
                    height,width = frame.shape[:2]
                ratio = min(1.,640/width)
                small = cv2.resize(frame,(round(width*ratio),round(height*ratio)),interpolation=cv2.INTER_AREA)
                image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                 data=cv2.cvtColor(small,cv2.COLOR_BGR2RGB))
                last_stamp = max(last_stamp+1,round(at*1000))
                result = detector.detect_for_video(image,last_stamp)
                detected = monotonic()
                hands = ()
                profile = dict(detector_ms=1000*(detected-started),inference_ms=0.,preparation_ms=0.)
                if result.hand_landmarks:
                    box = hand_box(result.hand_landmarks[0],width,height)
                    if box is not None:
                        response = self._process.infer(frame,box,right)
                        hands = (projected_hand(response['xy'],width,height,right),)
                        profile.update({k:response[k] for k in ('inference_ms','preparation_ms','precision')})
                profile.update(total_ms=1000*(monotonic()-started),
                               source_age_ms=1000*(monotonic()-at),source_size=(width,height))
                packet = LandmarkPacket(at,last_stamp,hands,monotonic())
                with self._condition:
                    if not self._closing and generation == self._generation:
                        self._latest = packet
                        self.last_profile = profile
        except Exception as error:
            with self._condition:
                if not self._closing:
                    self._error = error
                    self._latest = self._queued = None
        finally:
            try:
                if detector is not None:
                    detector.close()
            finally:
                try:
                    self._process.close()
                finally:
                    self._closed_event.set()

    def latest(self, after_timestamp=-1.):
        with self._condition:
            self._raise_error()
            if self._latest is None or self._latest.source_timestamp <= after_timestamp:
                return None
            return self._latest

    def invalidate(self):
        with self._condition:
            self._generation += 1
            self._queued = self._latest = None

    def close(self):
        with self._condition:
            self._closing = True
            self._queued = self._latest = None
            self._condition.notify_all()
        self._process.abort()

    def wait_closed(self, timeout=None):
        return self._closed_event.wait(timeout)
