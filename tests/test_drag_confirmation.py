from rehand.hand.controller import CommandType, HandController, PinchState
from rehand.hand.gestures import GestureObservation


CLOSED = GestureObservation(pinch_pressed=True, pinch_released=False, pinch_contact=True)
OPENED = GestureObservation(pinch_pressed=False, pinch_released=True)
UNCERTAIN = GestureObservation(pinch_pressed=False, pinch_released=False)


def dragging_controller():
    controller = HandController()
    controller.require_measured_drag_release = True
    for index in range(16):
        controller.update(CLOSED, now=1 + index/30)
    assert controller.state.mouse_pressed
    return controller


def test_ambiguous_pose_does_not_release_an_existing_drag():
    controller = dragging_controller()
    for index in range(30):
        commands = controller.update(UNCERTAIN, now=1.6 + index/30)
        assert not commands
        assert controller.state.mouse_pressed


def test_uncertainty_interrupts_rather_than_completes_release_confirmation():
    controller = dragging_controller()
    controller.update(OPENED, now=2)
    controller.update(UNCERTAIN, now=2.04)
    assert not controller.update(UNCERTAIN, now=2.08)
    assert controller.state.mouse_pressed
    controller.update(OPENED, now=2.11)
    controller.update(OPENED, now=2.14)
    assert controller.state.mouse_pressed
    commands = controller.update(OPENED, now=2.18)
    assert [command.type for command in commands] == [CommandType.LEFT_UP]
    assert not controller.state.mouse_pressed


def test_long_sample_gap_does_not_finish_an_old_release_candidate():
    controller = dragging_controller()
    controller.update(OPENED, now=2)
    assert not controller.update(OPENED, now=2.15)
    assert controller.state.mouse_pressed
    controller.update(OPENED, now=2.18)
    commands = controller.update(OPENED, now=2.22)
    assert [command.type for command in commands] == [CommandType.LEFT_UP]


def test_invisible_fingers_and_lost_hand_still_release_drag():
    controller = dragging_controller()
    hidden = GestureObservation(pinch_available=False, pinch_released=False)
    controller.update(hidden, now=2, pinch_available=False)
    commands = controller.update(hidden, now=2.26, pinch_available=False)
    assert [command.type for command in commands] == [CommandType.LEFT_UP]
    controller = dragging_controller()
    assert [command.type for command in controller.set_hand_missing(2)] == [CommandType.LEFT_UP]


def test_confirmation_is_opted_in_without_changing_other_controllers():
    from rehand.hand.landmarker import AsyncHandLandmarker
    from .test_simple_pipeline import Model, build
    assert AsyncHandLandmarker.require_measured_drag_release
    assert AsyncHandLandmarker.allow_partial_palm
    for strict in (False, True):
        model = Model()
        if strict:
            model.require_measured_drag_release = True
        _, _, pipeline, _, runtime = build(model)
        try:
            assert pipeline.controller.require_measured_drag_release == strict
        finally:
            runtime.close()
            pipeline.close()
