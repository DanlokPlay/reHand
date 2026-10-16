"""Reuse source/lifecycle code with a permanently virtual input sink."""
from collections import deque
from dataclasses import dataclass
import threading

from rehand.application import ApplicationService
from rehand.clock import monotonic
from rehand.hand.cursor import AbsolutePalmMapper
from rehand.hand.runtime import HandInputRuntime
from rehand.settings import SettingsStore
from rehand.virtual_mouse import VirtualMouse
from .live_model import LiveLandmarker
from .middle_pipeline import MiddlePipeline


class MemorySettings:
    def __init__(self,settings=None):
        self.value = SettingsStore().load() if settings is None else settings

    def load(self):
        return self.value

    def save(self,value):
        self.value = value


@dataclass(frozen=True)
class InputEvent:
    sequence: int
    type: str
    time: float
    position: tuple[int,int]


class EventMouse(VirtualMouse):
    def __init__(self,screen,*,clock=monotonic):
        super().__init__(screen)
        self.clock = clock
        self.events = deque(maxlen=256)
        self.sequence = 0

    def _event(self,kind):
        self.sequence += 1
        self.events.append(InputEvent(self.sequence,kind,self.clock(),self._position))

    def left_down(self):
        with self._lock:
            if not self.left_pressed:
                self.left_pressed = True
                self._event('left_down')
        return True

    def left_up(self):
        with self._lock:
            if self.left_pressed:
                self.left_pressed = False
                self._event('left_up')
        return True

    def release_all(self):
        with self._lock:
            if self.left_pressed:
                self._event('cancel')
            self.left_pressed = False
        return True

    def click(self):
        with self._lock:
            self._event('click')
        return True

    def double_click(self):
        with self._lock:
            self._event('double_click')
        return True

    def since(self,sequence):
        with self._lock:
            return tuple(event for event in self.events if event.sequence>sequence)

    def discard_history(self):
        with self._lock:
            self.events.clear()


class LiveService(ApplicationService):
    def __init__(self,screen,*,store=None,sources=None,model_factory=LiveLandmarker,clock=monotonic):
        self.mode = 'original'
        super().__init__(screen,EventMouse(screen,clock=clock),store=store or MemorySettings(),
                         sources=sources,model_factory=model_factory,clock=clock)

    def _initialize_model(self):
        # Same lifecycle as ApplicationService; only the isolated pipeline
        # constructor differs. The production application is left byte-for-byte.
        try:
            model = self.model_factory()
            with self.lock:
                canceled = self.closed
                if not canceled:
                    mapper = AbsolutePalmMapper(self.screen,self.settings.inverse_x,
                                                control_area=self.settings.active_control_area)
                    self.pipeline = MiddlePipeline(model,mapper,clock=self.clock)
                    if self.mode != 'original':
                        self.pipeline.set_mode(self.mode)
                    self.pipeline.controller.state.enabled = False
                    self.pipeline.controller.scroll_speed = self.settings.scroll_speed
                    self.pipeline.reset(self.mouse.position(),now=self.clock())
                    self.runtime = HandInputRuntime(self.pipeline,self.mouse,clock=self.clock)
                    if self._configuration_depth:
                        self.runtime.set_inhibited(True)
                    self._model_ready.set()
                    self._publish_locked()
            if canceled:
                model.close()
                wait = getattr(model,'wait_closed',None)
                if wait is not None:
                    wait()
        except Exception as error:
            with self.lock:
                if not self.closed:
                    self._error = f'Распознавание не запустилось: {error}'
                    self._publish_locked()

    def set_mode(self,mode):
        if mode not in ('original','trial'):
            raise ValueError(mode)
        with self.lock:
            self.mode = mode
            if self.runtime and not self.closed:
                enabled = self.pipeline.controller.state.enabled
                self.runtime.suspend()
                self.pipeline.set_mode(mode)
                self.runtime.resume()
                self.pipeline.controller.state.enabled = enabled and not self._configuration_depth
                self.runtime.last_action = ''
                self.runtime.last_action_at = 0
                self.runtime.scroll_steps = 0
                if self.virtual:
                    self.virtual.discard_history()
            self._publish_locked()

    def begin_test(self):
        with self.lock:
            if not super().begin_test():
                return False
            self.virtual = EventMouse(self.screen,clock=self.clock)
            self.runtime.mouse = self.virtual
            self.pipeline.set_mode(self.mode)
            self.runtime.resume()
            self.pipeline.controller.state.enabled = True
            self._publish_locked()
            return True
