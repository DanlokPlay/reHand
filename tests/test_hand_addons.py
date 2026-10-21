import threading
from dataclasses import replace
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rehand.hand.finger_addons import FingerAddons,FingerSample
from rehand.hand.finger_flow import FingerFlow
from rehand.hand.finger_input import FingerInput
from rehand.hand.gestures import observe_gestures
from .test_application import wait_for
from .test_double_pinch import tap_hand
from .test_simple_pipeline import OPEN,FRAME,Model,build,observe
from .test_partial_palm import feed


class Samples:
    def __init__(self):
        self.rtmpose = True
        self.flow = False
        self.refined = self.primary = None
    def samples(self):
        return self.rtmpose,self.flow,self.refined,self.primary
    def invalidate(self):
        self.refined = self.primary = None


def sample(at,hand=OPEN,**changes):
    return FingerSample(at,hand.landmarks(),OPEN.landmarks(),(640,480),**changes)


def state():
    model = Model()
    model.allow_partial_palm = model.require_measured_drag_release = model.preserve_drag_on_finger_loss = True
    model.addons = Samples()
    result = build(model)
    result[2].visible_contact = True
    for t in (1.,1.04):
        model.addons.refined = sample(t)
        feed(result,t+.02,OPEN)
    return result


def refined(result,at,hand,*,primary=OPEN,apply=True,measured=True):
    result[1].addons.refined = sample(at,hand,measured=measured)
    output = observe(result,at+.02,hand=primary)
    if apply: result[-1].apply(output,result[-1].begin())
    return output


def finish(result):
    result[-1].close()
    result[2].close()


def drag(result):
    for i in range(12): refined(result,1.10+i/30,tap_hand(.3))
    assert result[3].left_pressed


def test_latest_only_queue_and_cancellation_discard_running_previous_mode():
    entered,release = threading.Event(),threading.Event()
    calls = []
    class Refiner:
        def predict(self,frame,hand):
            value = int(frame[0,0,0]);calls.append(value)
            if value == 1:
                entered.set();assert release.wait(3)
            return hand,1.
    addons = FingerAddons(factory=Refiner)
    addons.configure(True,False)
    try:
        addons.observe(np.full_like(FRAME,1),OPEN.landmarks().landmark,1.)
        assert entered.wait(1)
        for i in range(2,10): addons.observe(np.full_like(FRAME,i),OPEN.landmarks().landmark,float(i))
        old = addons.token()
        addons.invalidate()
        # An old MediaPipe completion cannot queue work into the new mode.
        addons.observe(np.full_like(FRAME,20),OPEN.landmarks().landmark,20.,token=old)
        addons.observe(np.full_like(FRAME,10),OPEN.landmarks().landmark,10.)
        release.set()
        wait_for(lambda:addons.samples()[2] is not None)
        assert calls == [1,10]
        assert addons.samples()[2].at == 10.
    finally:
        release.set();addons.close();assert addons.wait_closed(3)


def test_parallel_crop_request_is_not_queued_again_after_primary_finishes():
    entered,release = threading.Event(),threading.Event()
    calls = []
    class Refiner:
        def predict(self,frame,hand):
            calls.append(int(frame[0,0,0]))
            entered.set();assert release.wait(3)
            return hand,1.
    addons = FingerAddons(factory=Refiner)
    addons.configure(True,False)
    try:
        token = addons.token()
        assert addons.queue_refinement(np.full_like(FRAME,7),OPEN.landmarks(),1.,token=token)
        assert entered.wait(1)
        addons.observe(np.full_like(FRAME,8),OPEN.landmarks().landmark,1.,token=token)
        assert addons.samples()[3].at == 1.
        assert addons.pending is None
        release.set()
        wait_for(lambda:addons.samples()[2] is not None)
        assert calls == [7]
        addons.invalidate()
        assert not addons.queue_refinement(FRAME,OPEN.landmarks(),1.04,token=token)
    finally:
        release.set();addons.close();assert addons.wait_closed(3)


def test_landmarker_starts_refiner_on_new_image_before_primary_inference_finishes(monkeypatch):
    from rehand.hand.landmarker import AsyncHandLandmarker
    entered,release = threading.Event(),threading.Event()
    calls = []
    class Native:
        def detect_for_video(self,image,stamp):
            calls.append(stamp)
            if len(calls) == 2:
                entered.set();assert release.wait(3)
            return NS(hand_landmarks=[OPEN.landmarks().landmark],
                      handedness=[[NS(category_name='Right',score=1.)]])
        def close(self): pass
    class Refiner:
        def predict(self,frame,hand): return hand,1.
    monkeypatch.setattr('rehand.hand.landmarker.mp.tasks.vision.HandLandmarker.create_from_options',lambda options:Native())
    model = AsyncHandLandmarker()
    model.addons = FingerAddons(factory=Refiner)
    model.addons.configure(True,False)
    try:
        model.submit(FRAME,1.)
        wait_for(lambda:model.latest() is not None and model.addons.samples()[2] is not None)
        model.submit(FRAME,1.04)
        assert entered.wait(1)
        wait_for(lambda:model.addons.samples()[2].at == 1.04)
        assert model.latest().source_timestamp == 1.
        release.set()
        wait_for(lambda:model.latest().source_timestamp == 1.04)
    finally:
        release.set();model.close();assert model.wait_closed(3)


def test_initialization_error_is_local_and_primary_results_remain_available():
    def failure(): raise RuntimeError('missing runtime')
    addons = FingerAddons(factory=failure)
    addons.configure(True,False)
    try:
        addons.observe(FRAME,OPEN.landmarks().landmark,1.)
        wait_for(lambda:bool(addons.status()['error']))
        addons.observe(FRAME,OPEN.landmarks().landmark,1.04)
        assert 'missing runtime' in addons.status()['error']
        assert addons.samples()[3].at == 1.04
        assert addons.samples()[2] is None
    finally:
        addons.close();assert addons.wait_closed(2)


def test_flow_only_never_initializes_the_neural_model_and_failure_does_not_break_primary():
    def forbidden(): raise AssertionError('should not initialize')
    addons = FingerAddons(factory=forbidden)
    addons.configure(False,True)
    class Broken:
        def update(self,*args): raise ValueError('flow failed')
    addons.primary_flow = Broken()
    try:
        addons.observe(FRAME,OPEN.landmarks().landmark,1.)
        assert addons.samples()[3].measured
        assert 'flow failed' in addons.status()['error']
        assert not addons.status()['loading']
    finally:
        addons.close();assert addons.wait_closed(2)


def test_a_blocked_refiner_does_not_block_fresh_palm_motion():
    entered,release = threading.Event(),threading.Event()
    class Blocked:
        def predict(self,frame,hand):
            entered.set();assert release.wait(3)
            return hand,1.
    addons = FingerAddons(factory=Blocked)
    addons.configure(True,False)
    result = state()
    result[1].addons = addons
    try:
        addons.observe(FRAME,OPEN.landmarks().landmark,1.)
        assert entered.wait(1)
        for i in range(12):
            moved = replace(OPEN,points=tuple((x+i*.004,y,z) for x,y,z in OPEN.points))
            feed(result,1.10+i/30,moved)
        assert len(result[3].moves)>5
        assert result[3].moves[-1] != result[3].moves[0]
        assert not result[3].actions
        assert not release.is_set()
    finally:
        release.set();addons.close();assert addons.wait_closed(3);finish(result)


def test_refiner_controls_a_short_click_while_primary_stays_open():
    result = state()
    try:
        refined(result,1.10,tap_hand(.3))
        refined(result,1.14,tap_hand(.3))
        refined(result,1.18,OPEN)
        assert result[3].actions == ['click']
    finally: finish(result)


def test_refiner_arriving_between_primary_results_is_consumed_immediately():
    result = state()
    clock,model,pipeline,mouse,runtime = result
    try:
        # The primary packet is already consumed, and its hand is still fresh.
        observe(result,1.10)
        model.addons.refined = sample(1.10,tap_hand(.3))
        clock.now = 1.165
        output = runtime.poll()
        assert pipeline.pinch_measured
        assert output.gesture_timestamp == 1.10
        assert pipeline.controller.pinch_state.value == 'PENDING'
        assert pipeline.pinch_pointer.anchor == mouse.position()
        # Polling the same response cannot advance a gesture a second time.
        started = pipeline.controller.pinch_contact_at
        clock.now = 1.17
        runtime.poll()
        assert pipeline.controller.pinch_contact_at == started
    finally: finish(result)


def test_refiner_click_between_primary_packets_keeps_pointer_and_double_click_anchor():
    result = state()
    clock,model,pipeline,mouse,runtime = result
    try:
        observe(result,1.10)
        model.addons.refined = sample(1.10,tap_hand(.3))
        clock.now = 1.165
        runtime.poll()
        anchor = mouse.position()
        observe(result,1.18)
        model.addons.refined = sample(1.18,OPEN)
        clock.now = 1.245
        runtime.poll()
        assert mouse.actions == ['click']
        assert pipeline.pinch_pointer.click_position == anchor
        # A newer primary result still has a capture time before that click.
        output = observe(result,1.26,packet_time=1.22)
        runtime.apply(output,runtime.begin())
        assert pipeline.pinch_pointer.click_position == anchor
    finally: finish(result)


def test_empty_primary_result_revokes_cached_hand_before_late_refiner_arrives():
    result = state()
    clock,model,pipeline,mouse,runtime = result
    try:
        observe(result,1.10,hand=None)
        model.addons.refined = sample(1.10,tap_hand(.3))
        clock.now = 1.165
        runtime.poll()
        assert not mouse.actions
        assert pipeline.controller.pinch_state.value == 'OPEN'
        assert pipeline.finger_input.at < 1.10
    finally: finish(result)


def test_never_consumed_expired_refiner_cannot_start_contact_and_explains_delay():
    result = state()
    clock,model,pipeline,mouse,runtime = result
    try:
        observe(result,1.18)
        model.addons.refined = sample(1.10,tap_hand(.3))
        clock.now = 1.195
        runtime.poll()
        assert not mouse.actions and not pipeline.pinch_available
        assert 'устарел' in pipeline.finger_input.reason
        assert pipeline.finger_input.age_ms == pytest.approx(95.)
    finally: finish(result)


def test_waiting_for_one_finger_response_expires_without_completing_a_tap():
    result = state()
    clock,model,pipeline,mouse,runtime = result
    try:
        refined(result,1.10,tap_hand(.3))
        for i in range(10): feed(result,1.14+i/30,OPEN)
        refined(result,1.49,OPEN)
        assert not mouse.actions
        assert pipeline.controller.pinch_state.value == 'OPEN'
    finally: finish(result)


def test_brief_unknown_refiner_can_finish_a_tap_only_with_new_measured_opening():
    result = state()
    try:
        refined(result,1.10,tap_hand(.3))
        refined(result,1.14,tap_hand(.3),measured=False)
        assert not result[3].actions
        refined(result,1.18,OPEN)
        assert result[3].actions == ['click']
    finally: finish(result)


def test_unknown_refiner_cannot_advance_pending_contact_into_a_drag():
    result = state()
    try:
        refined(result,1.10,tap_hand(.3))
        for i in range(15): refined(result,1.14+i/30,tap_hand(.3),measured=False)
        refined(result,1.70,OPEN)
        assert not result[3].actions
    finally: finish(result)


@pytest.mark.parametrize('delay',[.04,.065,.08])
def test_async_refiner_delays_allow_click_drag_and_release_without_waiting_for_primary(delay):
    result = state()
    clock,model,pipeline,mouse,runtime = result
    from rehand.hand.landmarker import LandmarkPacket,LandmarkedHand
    model.addons.refined = None
    pending = []
    try:
        for step in range(1200):
            clock.now = now = 2+step*.002
            if step%20 == 0:  # 25 Hz camera; primary inference takes 20 ms.
                source = now-.02
                hand = tap_hand(.3) if 2.24<=source<2.40 or 2.70<=source<3.35 else OPEN
                pending.append((source+delay,sample(source,hand)))
                model.packet = LandmarkPacket(source,round(source*1000),
                    (LandmarkedHand(OPEN.landmarks(),OPEN.category(),1.),))
                pipeline.submit_frame(FRAME,source)
            ready = [entry for entry in pending if entry[0]<=now+1e-9]
            if ready:
                model.addons.refined = ready[-1][1]
                pending = [entry for entry in pending if entry[0]>now+1e-9]
            runtime.poll()
        assert mouse.actions == ['click','left_down','left_up']
        assert not mouse.left_pressed
    finally: finish(result)


def test_refiner_visible_opening_releases_even_while_primary_reports_contact():
    result = state()
    try:
        drag(result)
        for i in range(5): refined(result,1.55+i/30,OPEN,primary=tap_hand(.3))
        assert result[3].actions == ['left_down','left_up']
    finally: finish(result)


def test_repeating_one_contact_sample_cannot_start_a_drag_or_generate_a_click():
    result = state()
    try:
        refined(result,1.10,tap_hand(.3))
        for i in range(16): feed(result,1.15+i/30,OPEN)
        assert not result[3].actions
    finally: finish(result)


def test_missing_refiner_releases_a_drag_and_requires_a_new_measured_opening():
    result = state()
    try:
        drag(result)
        for i in range(30): feed(result,1.50+i/30,OPEN)
        assert result[3].actions == ['left_down','left_up']
        for i in range(12): refined(result,2.55+i/30,tap_hand(.3))
        assert not result[3].left_pressed
        for i in range(4): refined(result,3.+i/30,OPEN)
        for i in range(12): refined(result,3.20+i/30,tap_hand(.3))
        assert result[3].left_pressed
    finally: finish(result)


def test_dispatch_rechecks_finger_age_even_when_the_palm_is_still_fresh():
    result = state()
    try:
        refined(result,1.10,tap_hand(.3))
        output = refined(result,1.14,OPEN,apply=False)
        assert any(c.type.value == 'click' for c in output.commands)
        result[0].now = 1.235  # Palm: 75 ms; finger source: 95 ms.
        result[-1].apply(output,result[-1].begin())
        assert not result[3].actions
    finally: finish(result)


@pytest.mark.parametrize('reason',['expired','future','wrong_size','old_epoch','other_palm'])
def test_ineligible_finger_results_never_create_contact(reason):
    addons = Samples()
    at,now = 1.04,1.08
    record = sample(at,tap_hand(.3))
    router = FingerInput(not_before=1.)
    if reason == 'expired': now = 1.3
    if reason == 'future': record = replace(record,at=1.2)
    if reason == 'wrong_size': record = replace(record,size=(1280,720))
    if reason == 'old_epoch': router = FingerInput(not_before=1.05)
    if reason == 'other_palm':
        other = replace(OPEN,points=tuple((x+.5,y,z) for x,y,z in OPEN.points))
        record = replace(record,reference=other.landmarks())
    addons.refined = record
    decision = router.update(observe_gestures(OPEN.landmarks()),addons,OPEN.landmarks(),1.08,now,(640,480))
    assert not decision.observation.pinch_available and not decision.observation.pinch_pressed


def test_flow_predictions_are_unknown_contact_and_can_never_start_a_press():
    addons = Samples();addons.refined = sample(1.04,tap_hand(.3),measured=False)
    decision = FingerInput().update(observe_gestures(OPEN.landmarks()),addons,OPEN.landmarks(),1.08,1.08,(640,480))
    assert decision.predicted and decision.display is not None
    assert not decision.observation.pinch_available and not decision.observation.pinch_pressed


def test_real_optical_flow_bridges_a_landmark_jump_then_rebases_within_the_cap():
    rng = np.random.default_rng(123)
    frame = rng.integers(0,256,FRAME.shape,dtype=np.uint8)
    tracker = FingerFlow()
    hand = OPEN.landmarks()
    assert tracker.update(frame,hand,1.)[1]
    jumped = OPEN.landmarks();jumped.landmark[8].x += .12
    tracked,measured = tracker.update(frame,jumped,1.04)
    assert not measured and abs(tracked.landmark[8].x-hand.landmark[8].x)<.005
    assert not tracker.update(frame,jumped,1.08)[1]
    assert tracker.update(frame,jumped,1.16)[1]
    assert tracker.update(frame,jumped,1.20)[1]


def test_flow_gap_discards_the_old_prediction_instead_of_bridging_forever():
    frame = np.random.default_rng(2).integers(0,256,FRAME.shape,dtype=np.uint8)
    tracker = FingerFlow();tracker.update(frame,OPEN.landmarks(),1.)
    jumped = OPEN.landmarks();jumped.landmark[8].x += .12
    assert tracker.update(frame,jumped,1.30)[1]


def test_backward_inconsistency_prevents_using_a_forward_track(monkeypatch):
    import rehand.hand.finger_flow as module
    tracker = FingerFlow();tracker.update(FRAME,OPEN.landmarks(),1.)
    original = tracker.points.copy()
    calls = []
    def bad_roundtrip(*args,**kwargs):
        calls.append(True)
        points = original if len(calls)==1 else original+10
        return points[:,None].copy(),np.ones((21,1),np.uint8),np.zeros((21,1),np.float32)
    monkeypatch.setattr(module.cv2,'calcOpticalFlowPyrLK',bad_roundtrip)
    jumped = OPEN.landmarks();jumped.landmark[8].x += .12
    assert tracker.update(FRAME,jumped,1.04)[1]


def test_no_silent_fallback_to_primary_contacts_while_refiner_is_unavailable():
    result = state()
    result[1].addons.refined = None
    try:
        for i in range(20): feed(result,1.10+i/30,tap_hand(.3))
        assert not result[3].actions and result[3].moves
    finally: finish(result)


def test_short_flow_bridging_preserves_only_an_existing_drag():
    result = state()
    try:
        drag(result)
        for i in range(2): refined(result,1.50+i/30,tap_hand(.3),measured=False)
        assert result[3].left_pressed
        for i in range(6): refined(result,1.57+i/30,tap_hand(.3))
        assert result[3].actions == ['left_down']
        for i in range(4): refined(result,1.80+i/30,OPEN)
        assert result[3].actions == ['left_down','left_up']
    finally: finish(result)
