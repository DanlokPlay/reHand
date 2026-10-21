from __future__ import annotations

import math
import threading
import time
from ..clock import monotonic

from ..config import TRACKING_TUNING
from .controller import CommandType
from .session import TrackingState


class HandInputRuntime:
    """Serialize input and revoke results computed before cancellation."""

    def __init__(self, pipeline, mouse, *, clock=monotonic):
        self.pipeline = pipeline
        self.mouse = mouse
        self.clock = clock
        self.pipeline.pinch_pointer.double_click_seconds = getattr(mouse, 'double_click_seconds', .5)
        self.lock = threading.RLock()
        self.epoch = 0
        self.active = True
        self.closed = False
        self.inhibited = False
        self.error = ""
        self.last_action = ""
        self.last_action_at = 0.0
        self.scroll_steps = 0
        self._reset_scroll()

    def _reset_scroll(self):
        self._scroll_at = None
        self._scroll_rate = 0
        self._scroll_remainder = 0.0

    def _advance_scroll(self, output, now):
        controller = self.pipeline.controller
        rate = controller.scroll_rate
        action_at = output.gesture_timestamp if output.gesture_timestamp is not None else output.observation_timestamp
        if (not rate or not self._fresh_input_allowed(output, now,gestures=True)
                or controller.last_scroll_sample_at != action_at):
            self._reset_scroll()
            return
        if self._scroll_at is None or rate != self._scroll_rate:
            self._scroll_at, self._scroll_rate = now, rate
            self._scroll_remainder = 0.0
            return
        # Never queue old wheel movement after a delayed poll or camera gap.
        dt = min(.020, max(0.0, now-self._scroll_at))
        self._scroll_at = now
        self._scroll_remainder += dt*rate*120
        units = int(self._scroll_remainder + math.copysign(1e-9, self._scroll_remainder))
        if units:
            self._scroll_remainder -= units
            self._send(self.mouse.scroll, units/120, action='scroll')

    def begin(self):
        with self.lock:
            return self.epoch if self.active and not self.closed else None

    def is_current(self, token):
        with self.lock:
            return token is not None and token == self.epoch and self.active and not self.closed and not self.inhibited

    def set_inhibited(self, value):
        with self.lock:
            if self.closed:
                return
            self.inhibited = bool(value)
            self._reset_scroll()
            self.epoch += 1
            released = self.mouse.release_all()
            self.pipeline.reset(self.mouse.position(), now=self.clock())
            self.pipeline.controller.state.enabled = False
            if released is False:
                self.error = 'Не удалось отпустить кнопку мыши'

    def suspend(self, *, error=""):
        with self.lock:
            if self.closed:
                return
            self.epoch += 1
            self.active = False
            self._reset_scroll()
            released = self.mouse.release_all()
            self.pipeline.reset(self.mouse.position(), now=self.clock())
            if released is False:
                error = "Не удалось отпустить кнопку мыши"
            if error:
                self.error = error
                self.pipeline.controller.state.enabled = False

    def resume(self):
        with self.lock:
            if self.closed:
                return
            self.epoch += 1
            released = self.mouse.release_all()
            self._reset_scroll()
            self.pipeline.reset(self.mouse.position(), now=self.clock())
            self.error = "Не удалось отпустить кнопку мыши" if released is False else ""
            if self.error:
                self.pipeline.controller.state.enabled = False
            self.active = True

    def fail(self, error, token):
        with self.lock:
            if self.is_current(token):
                self.suspend(error=f"{type(error).__name__}: {error}")

    def _allowed(self, output, token):
        return self.is_current(token) and output.generation == self.pipeline.generation

    def _fresh_input_allowed(self, output, now, *, gestures=False):
        observation = output.observation_timestamp
        if gestures and output.gesture_timestamp is not None:
            finger = output.gesture_timestamp
            if not math.isfinite(finger) or not 0 <= now-finger <= TRACKING_TUNING.tracked_landmark_age:
                return False
        return (observation is not None and math.isfinite(observation)
                and 0 <= now - observation <= TRACKING_TUNING.tracked_landmark_age
                and output.session.state == TrackingState.TRACKED and output.enabled
                and not self.pipeline.controller.v_waiting_for_release)

    def _send(self, method, *args, action=""):
        result = method(*args)
        if result is False:
            self.error = "Windows не приняла команду мыши"
            self.pipeline.controller.state.enabled = False
            self.epoch += 1
            self.mouse.release_all()
            self.pipeline.reset(self.mouse.position(), now=self.clock())
            self._reset_scroll()
            return False
        if action:
            self.last_action, self.last_action_at = action, self.clock()
            if action == 'scroll':
                self.scroll_steps += args[0]
        return True

    def apply(self, output, token, *, now=None):
        current_time = self.clock() if now is None else float(now)
        with self.lock, self.pipeline.lock:
            if not self._allowed(output, token):
                return False
            if (self._fresh_input_allowed(output, current_time) and output.cursor_position is not None
                    and self.pipeline.controller.pointer_motion_allowed):
                if not self._send(self.mouse.move_to, *output.cursor_position):
                    return False
                self.pipeline.record_cursor_movement(self.clock() if now is None else current_time)
            for command in output.commands:
                # Cancellation is checked for every command, including release:
                # an old release must not release a drag in a new generation.
                if not self._allowed(output, token):
                    return False
                if command.type == CommandType.LEFT_UP:
                    self._send(self.mouse.left_up, action='left_up')
                elif self._fresh_input_allowed(output, self.clock() if now is None else current_time,gestures=True):
                    if command.type == CommandType.LEFT_DOWN:
                        self._send(self.mouse.left_down, action='left_down')
                    elif command.type == CommandType.CLICK:
                        self._send(self.mouse.click, action='click')
                    elif command.type == CommandType.DOUBLE_CLICK:
                        self._send(self.mouse.double_click, action='double_click')
                    elif command.type == CommandType.SCROLL:
                        self._send(self.mouse.scroll, command.amount, action='scroll')
                elif command.type == CommandType.CLICK:
                    # The pipeline prepared this point, but the click was not
                    # sent. It must not become the origin of a later pair.
                    self.pipeline.pinch_pointer.cancel_click_pair()
            if self._allowed(output, token):
                self._advance_scroll(output, self.clock() if now is None else current_time)
            if output.session.state == TrackingState.LOST and self.mouse.left_pressed:
                self.mouse.left_up()
            return True

    def poll(self, *, now=None):
        live_clock = now is None
        with self.lock:
            mouse_error = getattr(self.mouse, 'error', '')
            if mouse_error and not self.error:
                self.suspend(error=mouse_error)
            output = self.pipeline.poll(now, self.mouse.position())
            now = self.clock() if now is None else float(now)
            if self.active and not self.closed:
                self.apply(output, self.epoch, now=None if live_clock else now)
            return output

    def process_frame(self, frame, captured_at, token, *, working_max_width=None):
        # Submission can block in an adapter; keep the watchdog free to release
        # a lost hand. Only consumption + dispatch need the input lock.
        self.pipeline.submit_frame(frame, captured_at, working_max_width=working_max_width)
        with self.lock:
            if not self.is_current(token):
                return None
            return self.poll()

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.epoch += 1
            self.active = False
            self.closed = True
            self._reset_scroll()
            self.mouse.release_all()
            self.pipeline.reset(self.mouse.position(), now=self.clock())


class HandWorkerPause(threading.Event):
    """Source-switch pause always revokes pending input before it returns."""

    def __init__(self, runtime):
        super().__init__()
        self.runtime = runtime

    def set(self):
        super().set()
        self.runtime.suspend()

    def clear(self):
        self.runtime.resume()
        super().clear()
