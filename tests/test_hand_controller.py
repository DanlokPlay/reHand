from rehand.hand.controller import CommandType, HandController
from rehand.hand.gesture_engine import GestureEngine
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


def test_short_v_detection_does_not_interrupt_pointer_motion():
    controller = HandController()

    feed(controller, 0.0, 0.20, 0.05, True)

    assert controller.state.enabled
    assert controller.pointer_motion_allowed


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


def test_short_pinch_emits_click_without_mouse_down():
    controller = HandController()
    commands = _pinch_cycle(controller, 1.0)
    assert [command.type for command in commands] == [CommandType.CLICK]
    assert not controller.state.mouse_pressed


def test_pinch_at_15_fps_can_be_clicked_before_drag_threshold():
    controller = HandController()
    commands = []
    for index in range(5):
        commands.extend(controller.update(
            GestureObservation(pinch_pressed=True), now=1.0 + index / 15,
        ))
    commands.extend(controller.update(GestureObservation(), now=1.0 + 5 / 15))

    assert [command.type for command in commands] == [CommandType.CLICK]


def test_deep_pinch_does_not_start_drag_before_hold_time():
    controller = HandController()

    commands = controller.update(
        GestureObservation(pinch_pressed=True, pinch_deep=True),
        now=1.0,
    )

    assert commands == []
    assert not controller.state.mouse_pressed


def test_tracking_hold_does_not_create_or_release_actions_early():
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

    assert commands == []
    assert blocked == []


def test_two_short_pinches_emit_two_clicks():
    controller = HandController()
    commands = _pinch_cycle(controller, 1.0) + _pinch_cycle(controller, 1.5)
    assert [command.type for command in commands] == [CommandType.CLICK, CommandType.CLICK]


def test_two_quick_pinches_can_form_a_double_click():
    controller = HandController()
    commands = []
    for now, pressed in ((1.0, True), (1.07, False), (1.15, True), (1.23, False)):
        commands.extend(controller.update(GestureObservation(pinch_pressed=pressed), now=now))
    assert [command.type for command in commands] == [CommandType.CLICK, CommandType.CLICK]


def test_v_classification_cannot_swallow_a_pending_click_release():
    controller = HandController()
    controller.update(GestureObservation(pinch_pressed=True), now=1.0)
    commands = controller.update(GestureObservation(v_sign=True), now=1.08)
    assert [command.type for command in commands] == [CommandType.CLICK]
    assert controller.state.enabled


def test_short_deep_pinch_clicks_at_16_5_fps_for_any_sample_phase():
    step = 1 / 16.5
    for phase_index in range(30):
        controller = HandController()
        engine = GestureEngine()
        commands = []
        phase = step * phase_index / 30
        for index in range(9):
            now = phase + index * step
            closed = now < 0.08
            raw = GestureObservation(
                pinch_pressed=closed,
                pinch_deep=closed,
                pinch_released=not closed,
            )
            commands.extend(controller.update(engine.update(raw, now), now=now))
        assert [command.type for command in commands] == [CommandType.CLICK]


def test_two_short_deep_pinches_are_not_blocked_at_16_5_fps():
    step = 1 / 16.5
    for phase_index in range(30):
        controller = HandController()
        engine = GestureEngine()
        commands = []
        phase = step * phase_index / 30
        for index in range(11):
            now = phase + index * step
            closed = now < 0.08 or 0.17 <= now < 0.25
            raw = GestureObservation(
                pinch_pressed=closed,
                pinch_deep=closed,
                pinch_released=not closed,
            )
            commands.extend(controller.update(engine.update(raw, now), now=now))
        assert [command.type for command in commands] == [CommandType.CLICK, CommandType.CLICK]


def _scroll_rates(step):
    controller = HandController()
    controller.scroll_speed = 5
    controller.last_update_at = 0.0
    rates = []
    now = step
    while now <= 1.0 + 1e-9:
        assert controller.update(GestureObservation(scroll_direction="scroll_up"), now=now) == []
        rates.append(controller.scroll_rate)
        now += step
    return set(rates)


def test_scroll_speed_is_steps_per_second_and_does_not_depend_on_fps():
    assert _scroll_rates(0.02) == {5}
    assert _scroll_rates(0.05) == {5}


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
