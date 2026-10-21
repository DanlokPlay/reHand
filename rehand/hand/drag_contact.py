"""Bound a drag without fresh contact; require opening after cancellation."""


class DragContactWatch:
    SAMPLE_GAP = .18
    CONTACT_RECOVERY = .12
    OPEN_CONFIRMATION = .06

    def __init__(self, grace):
        self.grace = float(grace)
        self.requires_open = False
        self.reset()

    def reset(self):
        # Losing/reacquiring the palm must not rearm a cancelled pinch.
        self.uncertain_since = self.contact_since = self.open_since = self.last_at = None

    def update(self, measured, at, *, available, held):
        if self.last_at is not None and not 0 < at-self.last_at <= self.SAMPLE_GAP:
            self.contact_since = self.open_since = None
        self.last_at = at
        opening = available and measured.pinch_released and not measured.pinch_pressed
        if self.requires_open:
            if opening:
                if self.open_since is None:
                    self.open_since = at
                elif at-self.open_since >= self.OPEN_CONFIRMATION-1e-9:
                    self.requires_open = False
                    self.open_since = None
            else:
                self.open_since = None
            return False
        if not held:
            self.uncertain_since = self.contact_since = None
            return False
        contact = measured.pinch_pressed if measured.pinch_contact is None else measured.pinch_contact
        if available and contact and not opening:
            if self.uncertain_since is not None:
                if self.contact_since is None:
                    self.contact_since = at
                elif at-self.contact_since >= self.CONTACT_RECOVERY-1e-9:
                    self.uncertain_since = self.contact_since = None
        else:
            self.contact_since = None
            if self.uncertain_since is None:
                self.uncertain_since = at
        if self.uncertain_since is not None and at-self.uncertain_since >= self.grace-1e-9:
            self.requires_open = True
            self.reset()
            return True
        return False
