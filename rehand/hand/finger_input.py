"""Route contact from one provider and consume each measured sample once."""
from dataclasses import dataclass,replace
import math

from .gestures import observe_gestures


@dataclass(frozen=True)
class FingerDecision:
    observation: object
    update: bool = True
    display: object = None
    predicted: bool = False


def unknown(base):
    return replace(base,pinch_available=False,pinch_pressed=False,pinch_contact=False,
                   pinch_released=False,pinch_ready=False,pinch_deep=False,
                   scroll_direction=None,scroll_measured=False,v_sign=False)


class FingerInput:
    MAX_AGE = .09
    SAMPLE_GAP = .18

    def __init__(self, not_before=-math.inf):
        self.at = -math.inf
        self.not_before = not_before
        self.external = False
        self.last = None
        self.source = 'MediaPipe'
        self.predicted = False
        self.reason = ''
        self.age_ms = None

    def update(self, base, addons, hand, at, now, size, *, pressed=False, dragging=False, drag_release=30):
        if addons is None:
            self.external = False
            return FingerDecision(base)
        rtmpose,flow,refined,primary = addons.samples()
        self.external = rtmpose
        self.source = 'RTMPose' if rtmpose else 'MediaPipe'
        sample = refined if rtmpose else primary
        if not rtmpose and not flow: return FingerDecision(base)
        self.age_ms = (now-sample.at)*1000 if rtmpose and sample is not None else None
        valid = sample is not None and sample.size == size and self.not_before <= sample.at <= at
        if valid and not rtmpose: valid = sample.at == at
        if valid and rtmpose:
            aspect = size[0]/size[1]
            def palm(points):
                p = points.landmark
                center = (sum(p[i].x*aspect for i in (0,5,9,17))/4,sum(p[i].y for i in (0,5,9,17))/4)
                scale = max(math.hypot((p[0].x-p[9].x)*aspect,p[0].y-p[9].y),
                            math.hypot((p[5].x-p[17].x)*aspect,p[5].y-p[17].y),1e-6)
                return center,scale
            center,scale = palm(hand)
            previous,old_scale = palm(sample.reference)
            valid = math.dist(center,previous) <= .75*max(scale,old_scale) and .5 <= scale/old_scale <= 2
        fresh = sample is not None and 0 <= now-sample.at <= self.MAX_AGE
        if not valid or not fresh:
            self.predicted = False
            # No new answer is not a new negative measurement. A result can be
            # fresh when first consumed and expire while the next one runs.
            # Keep only the action state across that normal interval; never
            # replay contact, advance a hold, or authorize input from it.
            waiting = (valid and sample.measured
                       and sample.at == self.at and self.last is not None
                       and self.MAX_AGE < now-sample.at <= self.SAMPLE_GAP)
            if rtmpose:
                self.reason = ('Ожидание ответа' if sample is None else
                    'Ответ не соответствует текущей руке' if not valid else
                    'Ожидание следующего ответа' if waiting else
                    f'Ответ устарел: {self.age_ms:.0f} мс' if now>=sample.at else 'Некорректное время ответа')
            return FingerDecision(unknown(base),update=not waiting) if rtmpose else FingerDecision(base)
        self.predicted = not sample.measured
        if not sample.measured:
            self.at = max(self.at,sample.at)
            self.reason = 'Сопровождение: касание не подтверждено'
            return FingerDecision(unknown(base),display=sample.landmarks,predicted=True)
        if not rtmpose:
            return FingerDecision(base)
        if sample.at <= self.at:
            return FingerDecision(self.last or unknown(base),update=False,display=sample.landmarks)
        fingers = observe_gestures(sample.landmarks,already_pressed=pressed,dragging=dragging,
                                   drag_release=drag_release,frame_aspect=size[0]/size[1],visible_contact=True)
        changes = {name:getattr(fingers,name) for name in ('pinch_available','pinch_pressed','pinch_contact',
                    'pinch_released','pinch_ready','pinch_deep')}
        observation = replace(base,**changes)
        self.at,self.last = sample.at,observation
        self.reason = ('Большой / указательный вне кадра' if not fingers.pinch_available else
                       'Касание распознано' if fingers.pinch_pressed else
                       'Пальцы разомкнуты' if fingers.pinch_released else 'Положение пальцев неуверенное')
        return FingerDecision(observation,display=sample.landmarks)
