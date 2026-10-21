"""A fresh palm must not keep an unconfirmed mouse button down forever."""
from dataclasses import replace

import pytest

from rehand.hand.gestures import GestureObservation
from .test_contact_continuity import begin_drag, state
from .test_partial_palm import feed, hand


def shifted(sample, dx):
    return replace(sample, points=tuple((x+dx, y, z) for x, y, z in sample.points))


def test_long_finger_uncertainty_releases_without_click_and_requires_opening_before_another_grab():
    s = state()
    try:
        begin_drag(s)
        for i in range(18):
            feed(s, 1.5+i/30, hand(.12, hidden=(7, 8)))
            assert s[3].left_pressed
        feed(s, 2.11, hand(.12, hidden=(7, 8)))
        assert not s[3].left_pressed
        assert s[3].actions == ['left_down', 'left_up']
        assert s[2].controller.pinch_rearm_required
        moves = len(s[3].moves)
        for i in range(60):
            feed(s, 2.14+i/30, shifted(hand(.12), i*.001))
        assert s[3].actions == ['left_down', 'left_up']
        assert len(s[3].moves) > moves
        assert s[2].controller.pinch_rearm_required
        for i in range(6): feed(s, 4.2+i/30, hand(.9))
        assert not s[2].controller.pinch_rearm_required
        for i in range(14): feed(s, 4.4+i/30, hand(.12))
        assert s[3].actions == ['left_down', 'left_up', 'left_down']
    finally:
        s[-1].close(); s[2].close()


@pytest.mark.parametrize('available_neutral', [False, True])
def test_short_closed_spikes_do_not_extend_an_unconfirmed_drag_forever(monkeypatch, available_neutral):
    s = state()
    try:
        begin_drag(s)
        unknown = GestureObservation(pinch_available=available_neutral, pinch_pressed=False,
                                     pinch_contact=False, pinch_released=False)
        closed = GestureObservation(pinch_pressed=True, pinch_contact=True, pinch_released=False)
        measured = [unknown]
        monkeypatch.setattr('rehand.hand.simple_pipeline.observe_gestures', lambda *_a, **_kw: measured[0])
        for i in range(40):
            measured[0] = unknown if i % 2 == 0 else closed
            feed(s, 1.5+i/30, shifted(hand(.12), i*.001))
        assert s[3].actions == ['left_down', 'left_up']
        assert not s[3].left_pressed and s[2].controller.pinch_rearm_required
    finally:
        s[-1].close(); s[2].close()


def test_sustained_contact_recovers_after_a_short_occlusion_without_extra_press_delay():
    s = state()
    try:
        begin_drag(s)
        for i in range(9): feed(s, 1.5+i/30, hand(.12, hidden=(7, 8)))
        for i in range(7): feed(s, 1.8+i/30, hand(.12))
        for i in range(12): feed(s, 2.03+i/30, hand(.12, hidden=(7, 8)))
        assert s[3].left_pressed and s[3].actions == ['left_down']
        for i in range(5): feed(s, 2.47+i/30, hand(.9))
        assert s[3].actions == ['left_down', 'left_up']
        assert not s[2].controller.pinch_rearm_required
    finally:
        s[-1].close(); s[2].close()


def test_sustained_measured_contact_has_no_maximum_drag_duration():
    s = state()
    try:
        begin_drag(s)
        for i in range(120): feed(s, 1.5+i/30, hand(.12))
        assert s[3].left_pressed and s[3].actions == ['left_down']
    finally:
        s[-1].close(); s[2].close()


def test_brief_opening_spikes_cannot_reset_the_uncertainty_deadline(monkeypatch):
    s = state()
    try:
        begin_drag(s)
        unknown = GestureObservation(pinch_available=False, pinch_released=False)
        opening = GestureObservation(pinch_released=True, pinch_contact=False)
        closed = GestureObservation(pinch_pressed=True, pinch_contact=True, pinch_released=False)
        pattern = (unknown, opening, unknown, closed)
        measured = [unknown]
        monkeypatch.setattr('rehand.hand.simple_pipeline.observe_gestures', lambda *_a, **_kw: measured[0])
        for i in range(40):
            measured[0] = pattern[i % len(pattern)]
            feed(s, 1.5+i/30, hand(.12))
        assert s[3].actions == ['left_down', 'left_up']
        assert s[2].controller.pinch_rearm_required
    finally:
        s[-1].close(); s[2].close()


def test_palm_loss_does_not_rearm_the_cancelled_contact():
    s = state()
    try:
        begin_drag(s)
        for i in range(22): feed(s, 1.5+i/30, hand(.12, hidden=(7, 8)))
        for i in range(14): feed(s, 2.3+i/30, None)
        assert s[2].controller.pinch_rearm_required
        for i in range(22): feed(s, 2.8+i/30, hand(.12))
        assert s[3].actions == ['left_down', 'left_up']
        for i in range(6): feed(s, 3.6+i/30, hand(.9))
        assert not s[2].controller.pinch_rearm_required
    finally:
        s[-1].close(); s[2].close()


def test_stale_or_isolated_open_samples_cannot_rearm():
    from rehand.hand.drag_contact import DragContactWatch
    watch = DragContactWatch(.6)
    watch.requires_open = True
    opening = GestureObservation(pinch_released=True)
    watch.update(opening, 1., available=True, held=False)
    watch.update(opening, 1.3, available=True, held=False)
    assert watch.requires_open
    watch.update(opening, 1.34, available=True, held=False)
    assert watch.requires_open
    watch.update(opening, 1.38, available=True, held=False)
    assert not watch.requires_open
