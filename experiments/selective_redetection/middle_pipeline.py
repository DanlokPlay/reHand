"""Isolated middle-pinch trial over the unchanged original hand pipeline."""
from rehand.clock import monotonic
from rehand.config import TRACKING_TUNING
from rehand.hand.controller import CommandType, HandController, MouseCommand, PinchState
from rehand.hand.gesture_engine import GestureEngine
from rehand.hand.gestures import GestureObservation
from rehand.hand.pinch_pointer import PinchPointerGuard, PointerMotion
from rehand.hand.simple_pipeline import SimpleHandPipeline
from .middle_double import MiddleDouble, MiddlePose, measure_middle


class MiddleController(HandController):
    def __init__(self, owner):
        self.owner = owner
        super().__init__()

    def set_hand_missing(self, now=None):
        self.owner.middle.cancel()
        return super().set_hand_missing(now)

    def update(self, observation, confidence=1.0, handedness='', now=None, **kwargs):
        commands = super().update(observation, confidence, handedness, now, **kwargs)
        if self.owner.trial and self.owner.middle.take_fire() and self.pointer_motion_allowed:
            commands.append(MouseCommand(CommandType.DOUBLE_CLICK))
            self.last_double_click_at = now
            self.state.current_gesture = 'Двойной клик'
            self.state.gesture_detail = 'Большой + средний'
            self.release_feedback_until = now+.32
            self.state.release_pulse = now
        return commands


class MiddleEngine(GestureEngine):
    def __init__(self, owner):
        self.owner = owner
        super().__init__()

    def reset(self):
        super().reset()
        self.owner.middle.reset()

    def update(self, measured, now=None):
        if self.owner.trial:
            controller = self.owner.controller
            update = self.owner.middle.update(self.owner.middle_pose, now,
                enabled=controller.pointer_motion_allowed,
                index_busy=controller.pinch_state != PinchState.OPEN or self.pinch.active)
            if update.suppress:
                # No old V/scroll/index candidate can escape while the middle
                # gesture owns input. Geometry for pointer holding is separate.
                super().reset()
                return GestureObservation(scroll_neutral=True)
        return super().update(measured, now)


class MiddlePointer(PinchPointerGuard):
    def __init__(self, owner, screen):
        self.owner = owner
        super().__init__(screen)

    def reset(self):
        super().reset()
        self.middle_anchor = None

    def update(self, target, cursor, measured, pinch_state, now):
        output = self.owner.middle.output
        if self.owner.trial and output.locked:
            first = self.middle_anchor is None
            if first:
                self.middle_anchor = cursor
            self.anchor = self.drag_offset = self.recovery = None
            return PointerMotion(self.middle_anchor, held=True, reanchor=first)
        if self.middle_anchor is not None:
            self.anchor, self.middle_anchor = self.middle_anchor, None
        if self.owner.trial and output.suppress:
            measured = GestureObservation(scroll_neutral=True)
        return super().update(target, cursor, measured, pinch_state, now)


class MiddlePipeline(SimpleHandPipeline):
    def __init__(self, landmarker, cursor_mapper, *, clock=monotonic):
        self.trial = False
        self.middle = MiddleDouble()
        self.middle_pose = MiddlePose()
        super().__init__(landmarker, cursor_mapper, MiddleController(self), clock=clock)
        self.gesture_engine = MiddleEngine(self)
        self.pinch_pointer = MiddlePointer(self, cursor_mapper.screen)

    def set_mode(self, mode):
        if mode not in ('original', 'trial'):
            raise ValueError(mode)
        self.trial = mode == 'trial'
        self.middle.reset()
        # Flush native VIDEO state/queued results on either switch. The previous
        # quality experiment's IMAGE path is never selected in this trial.
        self.landmarker.set_mode('original')

    def _consume_packet(self, packet, current_time, current_cursor):
        if self.trial:
            self.middle_pose = MiddlePose()
            if packet is not None and packet.source_timestamp > self.last_timestamp:
                hand = self._select(packet)
                if hand is None or not 0 <= current_time-packet.source_timestamp <= TRACKING_TUNING.tracked_landmark_age:
                    self.middle.cancel()
                else:
                    width, height = self._frame_size or (1, 1)
                    self.middle_pose = measure_middle(hand.landmarks, width/height)
            elif self.middle.last_at is not None and current_time-self.middle.last_at > TRACKING_TUNING.acquisition_max_gap:
                self.middle.cancel()
        return super()._consume_packet(packet, current_time, current_cursor)
