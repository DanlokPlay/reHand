"""Optional gates around the unchanged SimpleHandPipeline for a live trial."""
from dataclasses import replace

from rehand.clock import monotonic
from rehand.hand.controller import HandController, PinchState
from rehand.hand.gesture_engine import GestureEngine
from rehand.hand.pinch_pointer import PinchPointerGuard, PointerMotion
from rehand.hand.simple_pipeline import SimpleHandPipeline
from .recovery import Decision, GuardedActions


class ControllerSwitch:
    def __init__(self, owner):
        object.__setattr__(self,'owner',owner)

    def __getattr__(self,name):
        return getattr(self.owner.actions.controller if self.owner.trial else self.owner.original_controller,name)

    def __setattr__(self,name,value):
        setattr(self.owner.actions.controller,name,value)
        setattr(self.owner.original_controller,name,value)

    def update(self,observation,confidence=1.0,handedness='',now=None,**kwargs):
        if not self.owner.trial:
            return self.owner.original_controller.update(observation,confidence,handedness,now,**kwargs)
        return self.owner.actions.update(observation,monotonic() if now is None else now,
                                        reliable=self.owner.quality.fingers_valid)

    def set_hand_missing(self,now=None):
        if not self.owner.trial:
            return self.owner.original_controller.set_hand_missing(now)
        return self.owner.actions.cancel(monotonic() if now is None else now)


class EngineSwitch:
    def __init__(self,owner):
        self.owner = owner

    def update(self,measured,now):
        return measured if self.owner.trial else self.owner.original_engine.update(measured,now)

    def reset(self):
        self.owner.original_engine.reset()
        self.owner.actions.engine.reset()
        self.owner.actions.last_at = float('-inf')
        self.owner.actions.uncertain_since = None
        self.owner.actions.open_samples = 0


class PointerSwitch(PinchPointerGuard):
    def __init__(self,owner,screen):
        self.owner = owner
        super().__init__(screen)

    def update(self,target,cursor,measured,pinch_state,now):
        if self.owner.trial and not self.owner.quality.fingers_valid:
            if pinch_state == PinchState.DRAGGING:
                # This is the confirmed button state, not a fabricated landmark.
                # Keep palm motion while the action gate's short grace is active.
                measured = replace(measured,pinch_pressed=True,pinch_available=False)
            elif pinch_state in (PinchState.PENDING,PinchState.RELEASING):
                return PointerMotion(cursor,held=True)
            else:
                measured = replace(measured,pinch_pressed=False,pinch_ready=False,pinch_available=False)
        return super().update(target,cursor,measured,pinch_state,now)


class LivePipeline(SimpleHandPipeline):
    def __init__(self,landmarker,cursor_mapper,*,clock=monotonic):
        self.trial = False
        self.quality = Decision(None,True,True)
        self.actions = GuardedActions()
        self.original_controller = HandController()
        self.original_engine = GestureEngine()
        super().__init__(landmarker,cursor_mapper,ControllerSwitch(self),clock=clock)
        self.gesture_engine = EngineSwitch(self)
        self.pinch_pointer = PointerSwitch(self,cursor_mapper.screen)

    def set_mode(self,mode):
        self.trial = mode == 'trial'
        self.quality = Decision(None,not self.trial,not self.trial)
        self.landmarker.set_mode(mode)

    def _consume_packet(self,packet,current_time,current_cursor):
        if packet is not None:
            self.quality = self.landmarker.quality_for(packet.source_timestamp)
        return super()._consume_packet(packet,current_time,current_cursor)
