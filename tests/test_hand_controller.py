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


def test_v_switches_after_four_tenths_of_a_second():
    controller = HandController()

    feed(controller, 0.0, 0.39, 0.01, True)
    assert controller.state.enabled
    feed(controller, 0.40, 0.41, 0.01, True)
    assert not controller.state.enabled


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


def _pinch_cycle(controller, start):
    commands = []
    now = start
    while now <= start + 0.12:
        commands.extend(controller.update(GestureObservation(pinch_pressed=True), now=now))
        now += 0.02
    while now <= start + 0.42:
        commands.extend(controller.update(GestureObservation(), now=now))
        now += 0.02
    return commands


def test_pinch_presses_after_confirmation_and_releases_after_opening():
    controller = HandController()
    commands = _pinch_cycle(controller, 1.0)
    assert [command.type for command in commands] == [
        CommandType.LEFT_DOWN,
        CommandType.LEFT_UP,
    ]
    assert not controller.state.mouse_pressed


def test_deep_pinch_starts_drag_immediately():
    controller = HandController()

    commands = controller.update(
        GestureObservation(pinch_pressed=True, pinch_deep=True),
        now=1.0,
    )

    assert [command.type for command in commands] == [CommandType.LEFT_DOWN]
    assert controller.state.mouse_pressed


def test_hold_allows_explicit_release_but_not_new_action():
    controller = HandController()
    controller.state.mouse_pressed = True
    controller.pinch_dragging = True
    controller.pinch_was_pressed = True

    commands = controller.update(
        GestureObservation(pinch_released=True),
        now=2.0,
        allow_new_actions=False,
    )
    blocked = controller.update(
        GestureObservation(pinch_pressed=True, pinch_deep=True),
        now=2.1,
        allow_new_actions=False,
    )

    assert [command.type for command in commands] == [CommandType.LEFT_UP]
    assert blocked == []


def test_two_short_pinches_emit_two_normal_mouse_cycles():
    controller = HandController()
    commands = _pinch_cycle(controller, 1.0) + _pinch_cycle(controller, 1.5)
    assert [command.type for command in commands] == [
        CommandType.LEFT_DOWN,
        CommandType.LEFT_UP,
        CommandType.LEFT_DOWN,
        CommandType.LEFT_UP,
    ]


def _scroll_amount(step):
    controller = HandController()
    controller.scroll_speed = 5
    controller.scroll_up_confidence = 1.0
    controller.last_update_at = 0.0
    commands = []
    now = step
    while now <= 1.0 + 1e-9:
        commands.extend(
            controller.update(
                GestureObservation(scroll_direction="scroll_up"), now=now
            )
        )
        now += step
    return sum(command.amount for command in commands if command.type == CommandType.SCROLL)


def test_scroll_speed_is_steps_per_second_and_does_not_depend_on_fps():
    assert _scroll_amount(0.02) == 5
    assert _scroll_amount(0.05) == 5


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


def test_fingertip_warning_keeps_motion_enabled_then_safely_releases_drag():
    controller = HandController()
    controller.state.mouse_pressed = True
    controller.pinch_dragging = True
    commands = controller.set_gesture_warning(
        confidence=0.9,
        handedness="Right",
        release_actions=False,
        now=1.0,
    )
    assert commands == []
    assert controller.pointer_motion_allowed
    assert controller.state.mouse_pressed
    commands = controller.set_gesture_warning(
        confidence=0.9,
        handedness="Right",
        release_actions=True,
        now=1.23,
    )
    assert [command.type for command in commands] == [CommandType.LEFT_UP]
    assert not controller.state.mouse_pressed
