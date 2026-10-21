"""Conservative release evidence for an already-held MediaPipe drag."""
from dataclasses import replace
import math


class ContactContinuity:
    def __init__(self):
        self.reset()

    def reset(self):
        self.depth_open_at = self.last_at = None
        self.reason = ''

    def update(self, measured, image, at, aspect, *, held=False):
        self.reason = ''
        if not held or not measured.pinch_available:
            self.reset()
            return measured
        if self.last_at is None or not 0 < at-self.last_at <= .18:
            self.depth_open_at = None
        self.last_at = at
        if not measured.pinch_released:
            self.depth_open_at = None
            return measured
        points = image.landmark
        def vector(a, b):
            return ((points[a].x-points[b].x)*aspect, points[a].y-points[b].y,
                    (points[a].z-points[b].z)*aspect)
        scale = max(math.hypot(*vector(0, 9)), math.hypot(*vector(5, 17)), 1e-9)
        delta = vector(4, 8)
        planar, spatial = math.hypot(*delta[:2])/scale, math.hypot(*delta)/scale
        if planar >= .30:
            self.depth_open_at = None
            return measured
        # A large sustained depth opening remains observable even when its
        # image projection overlaps. Small inferred-depth changes are weaker
        # evidence than the existing contact, particularly through rotation.
        if spatial >= .95:
            if self.depth_open_at is None:
                self.depth_open_at = at
            elif at-self.depth_open_at >= .12:
                return measured
        else:
            self.depth_open_at = None
        self.reason = 'uncertain_depth'
        return replace(measured, pinch_available=False, pinch_pressed=False,
                       pinch_released=False, pinch_contact=False, pinch_deep=False,
                       pinch_ready=False, scroll_direction=None, scroll_measured=False,
                       v_sign=False)
