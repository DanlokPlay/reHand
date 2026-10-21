"""Independent optional refiner worker with one replaceable pending frame."""
from dataclasses import dataclass
import math
from types import SimpleNamespace as NS
import threading

from ..clock import monotonic
from .finger_flow import FingerFlow
from .refiner import HandRefiner


@dataclass(frozen=True)
class FingerSample:
    at: float
    landmarks: object | None
    reference: object
    size: tuple[int,int]
    measured: bool = True


class FingerAddons:
    def __init__(self, *, factory=HandRefiner, clock=monotonic):
        self.factory,self.clock = factory,clock
        self.condition = threading.Condition(threading.RLock())
        self.rtmpose = self.flow = self.closed = False
        self.epoch = 0
        self.pending = self.refined = self.primary = None
        self._last_refinement_at = -math.inf
        self.primary_flow,self.refiner_flow = FingerFlow(),FingerFlow()
        self.error = ''
        self.milliseconds = 0.
        self.loading = False
        self.failed_epoch = None
        self.finished = threading.Event()
        self.worker = threading.Thread(target=self._run,name='finger-refiner',daemon=True)
        self.worker.start()

    def configure(self, rtmpose, flow):
        with self.condition:
            self.rtmpose,self.flow = bool(rtmpose),bool(flow)
            self.error = ''
            self.loading = self.rtmpose
            self._invalidate()

    def _invalidate(self):
        self.epoch += 1
        self.pending = self.refined = self.primary = None
        self._last_refinement_at = -math.inf
        self.primary_flow,self.refiner_flow = FingerFlow(),FingerFlow()
        self.condition.notify_all()

    def invalidate(self):
        with self.condition: self._invalidate()

    def token(self):
        with self.condition: return self.epoch

    def queue_refinement(self, frame, hand, at, *, token):
        """Start on a current image using a recent palm only as its crop box."""
        with self.condition:
            if (self.closed or token != self.epoch or not self.rtmpose
                    or self.failed_epoch == self.epoch or at <= self._last_refinement_at):
                return False
            self._last_refinement_at = at
            self.pending = (frame.copy(),hand,at,self.epoch,self.refiner_flow,self.flow)
            self.condition.notify()
            return True

    def observe(self, frame, points, at, *, token=None):
        with self.condition:
            if self.closed or (token is not None and token != self.epoch): return
            if not points:
                self._invalidate()
                return
            epoch,rtmpose,flow,tracker = self.epoch,self.rtmpose,self.flow,self.primary_flow
        hand = NS(landmark=[NS(x=float(p.x),y=float(p.y),z=float(p.z)) for p in points])
        # Only the inexpensive image check runs on MediaPipe's worker. Heavy
        # inference is queued independently and cannot hold this publication.
        try:
            tracked,measured = tracker.update(frame,hand,at) if flow and not rtmpose else (hand,True)
        except Exception as error:
            tracked,measured = hand,True
            with self.condition:
                if epoch == self.epoch: self.error = f'Сопровождение: {error}'
        sample = FingerSample(at,tracked,hand,(frame.shape[1],frame.shape[0]),measured)
        with self.condition:
            if self.closed or epoch != self.epoch: return
            self.primary = sample
            if rtmpose:
                self.queue_refinement(frame,hand,at,token=epoch)

    def samples(self):
        with self.condition: return self.rtmpose,self.flow,self.refined,self.primary

    def status(self):
        with self.condition:
            return dict(rtmpose=self.rtmpose,flow=self.flow,error=self.error,
                        loading=self.loading,milliseconds=self.milliseconds)

    def _run(self):
        model = None
        try:
            while True:
                with self.condition:
                    self.condition.wait_for(lambda:self.closed or self.pending is not None or (model is not None and not self.rtmpose))
                    if self.closed: return
                    if not self.rtmpose:
                        model = None
                        continue
                    frame,hand,at,epoch,tracker,flow = self.pending
                    self.pending = None
                try:
                    if model is None: model = self.factory()
                    result,ms = model.predict(frame,hand)
                    result,measured = tracker.update(frame,result,at) if flow else (result,True)
                    sample = FingerSample(at,result,hand,(frame.shape[1],frame.shape[0]),measured)
                    with self.condition:
                        if not self.closed and epoch == self.epoch:
                            self.refined,self.milliseconds,self.loading = sample,float(ms),False
                            self.error = ''
                except Exception as error:
                    with self.condition:
                        if not self.closed and epoch == self.epoch:
                            self.error = f'RTMPose: {error}'
                            self.loading = False
                            self.failed_epoch = epoch
                            self.pending = self.refined = None
        finally:
            model = None
            self.finished.set()

    def close(self):
        with self.condition:
            self.closed = True
            self._invalidate()

    def wait_closed(self, timeout=None):
        return self.finished.wait(timeout)
