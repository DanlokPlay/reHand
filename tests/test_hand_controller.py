from rehand.hand.controller import CommandType, HandController
from rehand.hand.gestures import GestureObservation


def feed(controller, start, end, step, v_sign):
    now = start
    commands = []
    while now <= end + 1e-9:
        commands.extend(controller.update(GestureObservation(v_sign=v_sign), now=now))
        now += step
    return commands


def test_v_hold_pauses_and_requires_release_before_rearming():
    controller = HandController()
    feed(controller, 0.0, 1.0, 0.1, True)
    assert not controller.state.enabled
    feed(controller, 1.1, 2.3, 0.1, True)
    assert not controller.state.enabled
    feed(controller, 2.4, 2.8, 0.1, False)
    feed(controller, 2.9, 3.9, 0.1, True)
    assert controller.state.enabled


def test_pausing_releases_pressed_mouse():
    controller = HandController()
    controller.state.mouse_pressed = True
    commands = feed(controller, 0.0, 1.0, 0.1, True)
    assert any(command.type == CommandType.LEFT_UP for command in commands)
    assert not controller.state.mouse_pressed


def test_paused_controller_does_not_emit_clicks_or_scroll():
    controller = HandController()
    feed(controller, 0.0, 1.0, 0.1, True)
    feed(controller, 1.1, 1.5, 0.1, False)
    commands = []
    for index in range(20):
        commands.extend(
            controller.update(
                GestureObservation(pinch_pressed=True, scroll_direction="scroll_down"),
                now=1.6 + index * 0.1,
            )
        )
    assert commands == []


def test_two_short_pinches_emit_exactly_two_clicks():
    controller = HandController()

    controller.last_update_at = 1.0
    controller.pinch_was_pressed = True
    controller.pinch_started_at = 0.9
    first = controller.update(GestureObservation(), now=1.1)

    controller.pinch_was_pressed = True
    controller.pinch_started_at = 1.2
    second = controller.update(GestureObservation(), now=1.3)

    commands = first + second
    assert [command.type for command in commands] == [CommandType.CLICK, CommandType.CLICK]


def test_edge_warning_releases_drag_without_disabling_control():
    controller = HandController()
    controller.state.mouse_pressed = True
    commands = controller.set_edge_warning(
        confidence=0.9,
        handedness="Right",
        release_actions=True,
        now=1.0,
    )
    assert [command.type for command in commands] == [CommandType.LEFT_UP]
    assert controller.state.enabled
    assert controller.state.edge_warning
    assert not controller.state.mouse_pressed
