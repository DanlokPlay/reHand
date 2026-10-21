"""Explicitly labelled numeric capture with an independent repeated pair."""
from dataclasses import dataclass
import math
import threading

from .pinch_model import TrainingResult, train_repetitions
from ..storage import write_json


@dataclass(frozen=True)
class CalibrationStatus:
    step: int = 0
    recording: bool = False
    progress: float = 0.0
    samples: int = 0
    hand_visible: bool = False
    training: bool = False
    can_apply: bool = False
    message: str = ''
    sensitivity: float = 0.0
    specificity: float = 0.0


class PinchCalibration:
    DURATION = 4.0

    def __init__(self, clock, *, diagnostic_path=None, camera_id=''):
        self.clock = clock
        self.lock = threading.RLock()
        self.blocks = [[],[],[],[]]
        self.raw_blocks = [[],[],[],[]]
        self.diagnostic_path = diagnostic_path
        self.camera_id = camera_id
        self.step = 0
        self.started = self.ends = None
        self.last_sample = float('-inf')
        self.future = None
        self.result = None
        self.canceled = False
        self.message = ''

    def capture(self):
        with self.lock:
            if self.canceled or self.started is not None or self.step>=4:
                return False
            if self.clock()-self.last_sample>.25:
                self.message = 'Покажите кисть полностью в кадре.'
                return False
            self.blocks[self.step] = []
            self.raw_blocks[self.step] = []
            self.started = self.clock()
            self.ends = self.started+self.DURATION
            self.message = ''
            return True

    @staticmethod
    def _points(hand):
        try:
            values = [[float(p.x),float(p.y),float(p.z)] for p in hand.landmark]
            return values if len(values)==21 and all(math.isfinite(v) for p in values for v in p) else None
        except (AttributeError,TypeError,ValueError):
            return None

    def sample(self, vector, at, *, image=None, world=None, aspect=1.0):
        with self.lock:
            if self.canceled:
                return
            if vector is not None:
                self.last_sample = at
            if self.started is not None and self.started<=at<=self.ends:
                if vector is not None:
                    self.blocks[self.step].append(tuple(vector))
                self.raw_blocks[self.step].append(dict(at=at,features=vector,
                    image=self._points(image),world=self._points(world),aspect=aspect))

    def _report(self, result=None):
        with self.lock:
            return dict(version=1,camera_id=self.camera_id,step=self.step,
                blocks=[list(b) for b in self.blocks],raw_blocks=[list(b) for b in self.raw_blocks],
                result=None if result is None else dict(accepted=result.model is not None,message=result.message,
                    sensitivity=result.sensitivity,specificity=result.specificity))

    def save_report(self, executor):
        executor.submit(self._save_report,self._report(self.result))

    def _save_report(self, report):
        if self.diagnostic_path is not None:
            try:
                write_json(self.diagnostic_path,report)
            except OSError:
                pass  # Diagnostic failure cannot invalidate a usable profile.

    def _train(self, blocks, report):
        result = train_repetitions(blocks)
        report['result'] = dict(accepted=result.model is not None,message=result.message,
            sensitivity=result.sensitivity,specificity=result.specificity)
        self._save_report(report)
        return result

    def status(self, executor):
        with self.lock:
            now = self.clock()
            if self.started is not None and now>=self.ends:
                self.started = self.ends = None
                executor.submit(self._save_report,self._report())
                if len(self.blocks[self.step])<25:
                    self.message = 'Рука пропадала из кадра. Повторите этот шаг.'
                    self.blocks[self.step] = []
                else:
                    self.step += 1
            if self.step==4 and self.future is None and not self.canceled:
                blocks = [list(block) for block in self.blocks]
                self.future = executor.submit(self._train, blocks, self._report())
            if self.future is not None and self.future.done() and self.result is None and not self.canceled:
                try:
                    self.result = self.future.result()
                except Exception:
                    self.result = TrainingResult(None,'Настройка не завершилась. Предыдущий профиль сохранён.')
            count = len(self.blocks[min(self.step,3)])
            result = self.result
            return CalibrationStatus(self.step,self.started is not None,
                min(1,max(0,(now-self.started)/self.DURATION)) if self.started is not None else 0,
                count,now-self.last_sample<=.25,self.future is not None and result is None,
                result is not None and result.model is not None,
                result.message if result is not None else self.message,
                result.sensitivity if result is not None else 0,result.specificity if result is not None else 0)

    def cancel(self):
        with self.lock:
            self.canceled = True
            self.started = self.ends = None
            if self.future is not None:
                self.future.cancel()
