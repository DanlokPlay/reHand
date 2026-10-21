"""Click/drag/release regressions for the explicit image-contact trial."""
from dataclasses import replace
from types import SimpleNamespace as NS
import os

os.environ.setdefault('QT_QPA_PLATFORM','offscreen')

import pytest

from rehand.application import ApplicationService
from rehand.hand.gestures import observe_gestures
from rehand.hand.visible_contact import visible_contact_measurement
from rehand.hand.cursor import ScreenRect
from rehand.settings import SettingsStore
from rehand.virtual_mouse import VirtualMouse
from .test_application import Model as ServiceModel, Sources, wait_for
from .test_double_pinch import tap_hand
from .test_simple_pipeline import Model, OPEN, build
from .test_partial_palm import feed


def contact(*, dx=0, depth=1.0):
    sample = tap_hand(.3)
    points = [(x+dx,y,z) for x,y,z in sample.points]
    x,y,_ = points[8]
    points[8] = (x,y,points[4][2]+depth)
    return replace(sample,points=tuple(points))


def system():
    model = Model()
    model.allow_partial_palm = model.require_measured_drag_release = True
    model.preserve_drag_on_finger_loss = True
    result = build(model)
    result[2].visible_contact = True
    feed(result,1.0,OPEN)
    feed(result,1.04,OPEN)
    return result


def close(result):
    result[-1].close()
    result[2].close()


def test_explicit_mode_can_press_when_inferred_depth_disagrees_with_visible_contact():
    image = contact().landmarks()
    assert not observe_gestures(image,frame_aspect=4/3).pinch_pressed
    observed = observe_gestures(image,frame_aspect=4/3,visible_contact=True)
    assert observed.pinch_available and observed.pinch_pressed and not observed.pinch_released


def test_short_contact_releases_as_one_click_without_a_drag():
    result = system()
    try:
        feed(result,1.10,contact())
        feed(result,1.14,contact(depth=-1))
        assert not result[3].actions and not result[3].left_pressed
        feed(result,1.18,OPEN)
        feed(result,1.22,OPEN)
        assert result[3].actions == ['click']
    finally:
        close(result)


def test_drag_moves_and_visible_opening_releases_despite_wrong_image_depth():
    result = system()
    try:
        for i in range(12):
            feed(result,1.10+i/30,contact(depth=1 if i%2 else -1))
        assert result[3].actions == ['left_down'] and result[3].left_pressed
        before = result[3].moves[-1]
        for i in range(12):
            feed(result,1.50+i/30,contact(dx=.04,depth=1 if i%2 else -1))
        assert result[3].moves[-1] != before and result[3].left_pressed
        # The unreliable Z remains large during release as well. It must not
        # suppress an opening which is measured entirely in the image.
        points = list(OPEN.points)
        x,y,_ = points[8]
        points[8] = (x,y,points[4][2]+1.)
        opened = replace(OPEN,points=tuple(points))
        for i in range(5):
            feed(result,1.95+i/30,opened)
        assert result[3].actions == ['left_down','left_up']
        assert not result[3].left_pressed
    finally:
        close(result)


def test_finger_loss_cancels_drag_then_requires_opening_before_another_press():
    result = system()
    try:
        for i in range(12):
            feed(result,1.10+i/30,contact())
        points = list(contact().points)
        x,y,z = points[8]
        points[8] = (1.5,y,z)
        missing = replace(contact(),points=tuple(points))
        for i in range(24):
            feed(result,1.50+i/30,missing)
        assert result[3].actions == ['left_down','left_up']
        for i in range(12):
            feed(result,2.35+i/30,contact())
        assert not result[3].left_pressed
        for i in range(4):
            feed(result,2.80+i/30,OPEN)
        for i in range(12):
            feed(result,3.00+i/30,contact())
        assert result[3].left_pressed
    finally:
        close(result)


@pytest.mark.parametrize('stop',['pause','palm_loss'])
def test_pause_or_palm_loss_releases_without_click(stop):
    result = system()
    try:
        for i in range(12):
            feed(result,1.10+i/30,contact())
        if stop == 'pause':
            result[-1].suspend()
        else:
            for i in range(15):
                feed(result,1.50+i/30,None)
        assert result[3].actions == ['left_down','left_up']
        assert not result[3].left_pressed
    finally:
        close(result)


@pytest.mark.parametrize('aspect',[4/3,16/9,9/16])
@pytest.mark.parametrize('scale',[.05,.5,1.])
def test_contact_and_opening_are_invariant_to_image_size_and_aspect(aspect,scale):
    for sample,expected in ((contact(),True),(OPEN,False)):
        points = [( .5+(x-.5)*scale*.35*(4/3)/aspect,.5+(y-.5)*scale*.35,z) for x,y,z in sample.points]
        image = replace(sample,points=tuple(points)).landmarks()
        obs = observe_gestures(image,frame_aspect=aspect,visible_contact=True)
        assert obs.pinch_pressed == expected
        assert obs.pinch_released != expected


@pytest.mark.parametrize('bad',[[],[NS(x=.5,y=.5)]*21,[NS(x=float('nan'),y=.5)]*21])
def test_invalid_or_degenerate_projection_is_not_contact(bad):
    assert visible_contact_measurement(NS(landmark=bad),4/3) is None


def test_mode_reaches_pipeline_snapshot_and_excludes_the_old_trained_profile(tmp_path):
    screen = ScreenRect(0,0,1920,1080)
    service = ApplicationService(screen,VirtualMouse(screen),store=SettingsStore(tmp_path/'settings.json'),
                                 sources=Sources(),model_factory=ServiceModel,
                                 visible_contact=True,experimental_pinch=True)
    try:
        service.start()
        wait_for(lambda:service.latest().ready)
        assert service.latest().visible_contact and service.pipeline.visible_contact
        assert not service.latest().enabled
        assert not service.experimental_pinch and service.pipeline.pinch_model is None
    finally:
        service.close()
        service.wait_closed(3)


@pytest.mark.parametrize('arguments,expected',[([],False),(['--visible-contact'],True)])
def test_launcher_flag_selects_the_mode_before_any_camera_starts(monkeypatch,arguments,expected):
    from PySide6.QtWidgets import QApplication
    import rehand.app as module
    qt = QApplication.instance() or QApplication([])
    selected = []
    class Observed(Exception):
        pass
    def service(screen,mouse,**options):
        selected.append(options['visible_contact'])
        raise Observed
    monkeypatch.setenv('REHAND_NO_INPUT','1')
    monkeypatch.setattr(module.sys,'argv',['reHand',*arguments])
    monkeypatch.setattr(module,'get_monitors',lambda:[NS(x=0,y=0,width=1920,height=1080,is_primary=True)])
    monkeypatch.setattr(module,'ApplicationService',service)
    with pytest.raises(Observed):
        module.run()
    assert selected == [expected]
