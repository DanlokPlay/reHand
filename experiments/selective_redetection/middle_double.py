"""One confirmed middle pinch produces one double click, on visible opening."""
from dataclasses import dataclass
import math

from rehand.config import HAND_TUNING, TRACKING_TUNING
from rehand.hand.gestures import distance, hand_scale, recognize_fist


@dataclass(frozen=True)
class MiddlePose:
    valid: bool = False
    closed: bool = False
    opened: bool = False
    index_apart: bool = False


def measure_middle(landmarks, aspect):
    try:
        points = landmarks.landmark
        margin = HAND_TUNING.physical_edge_margin
        if (len(points) != 21 or not math.isfinite(aspect) or aspect <= 0
                or not all(math.isfinite(v) for p in points for v in (p.x, p.y, p.z))
                or not all(margin <= points[i].x <= 1-margin and margin <= points[i].y <= 1-margin
                           for i in (3, 4, 7, 8, 11, 12))):
            return MiddlePose()
        scale = hand_scale(landmarks, aspect)
        close = max(HAND_TUNING.pinch_min_close_distance, .44*scale)
        index_open = max(HAND_TUNING.pinch_min_open_distance, HAND_TUNING.pinch_open_scale*scale)
        def flat(a, b):
            return math.hypot((points[a].x-points[b].x)*aspect, points[a].y-points[b].y)
        return MiddlePose(not recognize_fist(landmarks, aspect),
                          distance(points[4], points[12], aspect) <= close,
                          flat(4, 12) >= 1.35*close, flat(4, 8) >= index_open)
    except (AttributeError, IndexError, TypeError, ValueError):
        return MiddlePose()


@dataclass(frozen=True)
class MiddleUpdate:
    locked: bool = False
    suppress: bool = False
    fired: bool = False
    stage: str = 'BLOCKED'


class MiddleDouble:
    CLOSE_SECONDS = .060
    OPEN_SECONDS = .040

    def __init__(self):
        self.reset()

    def reset(self):
        self.last_at = None
        self.owned = False
        self.cancel()

    def cancel(self):
        # Cancellation of our own gesture must not turn a remaining closed
        # finger into an ordinary click. Initial/index-owned blocking doesn't
        # inhibit the unchanged index controller.
        self.owned = getattr(self, 'owned', False)
        self.stage = 'BLOCKED'
        self.since = self.uncertain_since = None
        self.samples = 0
        self.pending_fire = False
        self.output = MiddleUpdate(suppress=self.owned)

    def take_fire(self):
        fired, self.pending_fire = self.pending_fire, False
        return fired

    def update(self, pose, now, *, enabled=True, index_busy=False):
        if not math.isfinite(now) or (self.last_at is not None and now <= self.last_at):
            return self.output
        if self.last_at is not None and now-self.last_at > TRACKING_TUNING.acquisition_max_gap:
            self.cancel()
        self.last_at = now
        self.pending_fire = False
        if self.uncertain_since is not None and now-self.uncertain_since >= HAND_TUNING.pinch_visibility_grace-1e-9:
            self.cancel()
        if not enabled:
            self.cancel()
            return self.output
        if index_busy:
            self.cancel()
            # An index action always owns its existing click/drag cycle.
            self.owned = False
            self.output = MiddleUpdate()
            return self.output

        clear_open = pose.valid and pose.opened and pose.index_apart
        clear_close = pose.valid and pose.closed and pose.index_apart
        if self.stage == 'BLOCKED':
            if clear_open:
                if self.since is None:
                    self.since = now
                self.samples += 1
                if self.samples >= 2 and now-self.since >= self.OPEN_SECONDS-1e-9:
                    self.stage, self.owned = 'IDLE', False
                    self.since, self.samples = None, 0
            else:
                self.since, self.samples = None, 0
        elif self.stage == 'IDLE':
            if clear_close:
                self.stage, self.owned = 'ARMING', True
                self.since, self.samples = now, 1
        elif clear_close:
            self.uncertain_since = None
            if self.stage == 'ARMING':
                if self.since is None:
                    self.since, self.samples = now, 0
                self.samples += 1
                if self.samples >= 2 and now-self.since >= self.CLOSE_SECONDS-1e-9:
                    self.stage, self.since, self.samples = 'HELD', None, 0
            elif self.stage == 'RELEASING':
                self.stage, self.since, self.samples = 'HELD', None, 0
        elif clear_open:
            self.uncertain_since = None
            if self.stage == 'ARMING':
                self.cancel()
            else:
                if self.stage != 'RELEASING':
                    self.stage, self.since, self.samples = 'RELEASING', now, 0
                self.samples += 1
                if self.samples >= 2 and now-self.since >= self.OPEN_SECONDS-1e-9:
                    self.stage, self.owned = 'IDLE', False
                    self.pending_fire = True
                    self.since, self.samples = None, 0
        else:
            if self.uncertain_since is None:
                self.uncertain_since = now
            if self.stage == 'ARMING':
                self.since, self.samples = None, 0
            elif self.stage == 'RELEASING':
                self.stage, self.since, self.samples = 'HELD', None, 0
            if now-self.uncertain_since >= HAND_TUNING.pinch_visibility_grace-1e-9:
                self.cancel()

        locked = self.stage in ('ARMING', 'HELD', 'RELEASING') or self.pending_fire
        self.output = MiddleUpdate(locked, locked or self.owned, self.pending_fire, self.stage)
        return self.output
