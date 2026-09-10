from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from ..config import HAND_TUNING, HandTuning
from ..state import HandControlState
from .gestures import GestureObservation, clamp, update_confidence
from .session import TrackingState


class CommandType(str, Enum):
    LEFT_DOWN = "left_down"
    LEFT_UP = "left_up"
    CLICK = "click"
    DOUBLE_CLICK = "double_click"
    SCROLL = "scroll"


@dataclass(frozen=True)
class MouseCommand:
    type: CommandType
    amount: int = 0


class HandController:
    def __init__(self, tuning: HandTuning = HAND_TUNING) -> None:
        self.tuning = tuning
        self.state = HandControlState()
        self.last_update_at: Optional[float] = None
        self.v_progress = 0.0
        self.v_release_progress = 0.0
        self.v_waiting_for_release = False
        self.fist_confidence = 0.0
        self.middle_drag_confidence = 0.0
        self.pinch_confidence = 0.0
        self.scroll_up_confidence = 0.0
        self.scroll_down_confidence = 0.0
        self.pinch_started_at = 0.0
        self.pinch_release_started_at = 0.0
        self.pinch_was_pressed = False
        self.pinch_dragging = False
        self.drag_requested = False
        self.scroll_accumulator = 0.0
        self.active_scroll_direction: Optional[str] = None
        self.release_feedback_until = 0.0
        self.last_click_at = 0.0
        self.last_double_click_at = 0.0
        self.last_pinch_click_at = 0.0
        self.scroll_speed = tuning.scroll_speed

    @property
    def pointer_motion_allowed(self) -> bool:
        return self.state.enabled and self.v_progress < 0.18 and not self.v_waiting_for_release

    def _dt(self, now: float) -> float:
        if self.last_update_at is None:
            self.last_update_at = now
            return 0.0
        dt = clamp(now - self.last_update_at, 0.001, 0.1)
        self.last_update_at = now
        return dt

    def _reset_actions(self) -> None:
        self.fist_confidence = 0.0
        self.middle_drag_confidence = 0.0
        self.pinch_confidence = 0.0
        self.scroll_up_confidence = 0.0
        self.scroll_down_confidence = 0.0
        self.pinch_started_at = 0.0
        self.pinch_release_started_at = 0.0
        self.pinch_was_pressed = False
        self.pinch_dragging = False
        self.drag_requested = False
        self.scroll_accumulator = 0.0
        self.active_scroll_direction = None

    def _update_toggle(self, v_sign: bool, dt: float) -> list[MouseCommand]:
        commands: list[MouseCommand] = []
        if self.v_waiting_for_release:
            self.v_progress = 1.0
            if v_sign:
                self.v_release_progress = 0.0
            else:
                self.v_release_progress += dt
                if self.v_release_progress >= self.tuning.v_release_seconds:
                    self.v_waiting_for_release = False
                    self.v_release_progress = 0.0
                    self.v_progress = 0.0
            self.state.v_progress = self.v_progress
            return commands

        if v_sign:
            self.v_progress += dt / self.tuning.v_hold_seconds
        else:
            self.v_progress -= dt / self.tuning.v_progress_fall_seconds
        self.v_progress = clamp(self.v_progress, 0.0, 1.0)
        self.state.v_progress = self.v_progress
        if self.v_progress >= 1.0:
            self.state.enabled = not self.state.enabled
            self.v_waiting_for_release = True
            self.v_release_progress = 0.0
            self._reset_actions()
            if self.state.mouse_pressed:
                commands.append(MouseCommand(CommandType.LEFT_UP))
                self.state.mouse_pressed = False
            self.state.current_gesture = "Управление включено" if self.state.enabled else "Управление на паузе"
            self.state.gesture_detail = "Уберите V-жест, чтобы продолжить"
            self.state.gesture_color = (255, 205, 91) if self.state.enabled else (77, 184, 255)
        return commands

    def set_hand_missing(self, now: Optional[float] = None) -> list[MouseCommand]:
        now = time.monotonic() if now is None else now
        self._dt(now)
        self.state.hand_visible = False
        self.state.tracking_state = TrackingState.LOST.value
        self.state.edge_warning = False
        self.state.gesture_warning = False
        self.state.hand_confidence = 0.0
        self.state.current_gesture = "Пауза" if not self.state.enabled else "Поднимите руку"
        self.state.gesture_detail = "Покажите ладонь в зоне распознавания"
        self.state.gesture_color = (121, 110, 255)
        commands: list[MouseCommand] = []
        if self.state.mouse_pressed:
            commands.append(MouseCommand(CommandType.LEFT_UP))
            self.state.mouse_pressed = False
        self._reset_actions()
        return commands

    def set_predicted(
        self,
        confidence: float,
        handedness: str,
        now: Optional[float] = None,
    ) -> list[MouseCommand]:
        now = time.monotonic() if now is None else now
        self._dt(now)
        self.state.hand_visible = True
        self.state.hand_confidence = confidence
        self.state.selected_handedness = handedness
        self.state.edge_warning = False
        self.state.gesture_warning = True
        self.state.tracking_state = TrackingState.PREDICTED.value
        self.state.current_gesture = "Движение продолжается"
        self.state.gesture_detail = "Уточняем положение ладони"
        self.state.gesture_color = (255, 177, 131)
        return []

    def set_tracking_hold(
        self,
        confidence: float,
        handedness: str,
        now: Optional[float] = None,
    ) -> list[MouseCommand]:
        now = time.monotonic() if now is None else now
        self._dt(now)
        self.state.hand_visible = True
        self.state.hand_confidence = confidence
        self.state.selected_handedness = handedness
        self.state.edge_warning = True
        self.state.gesture_warning = True
        self.state.tracking_state = TrackingState.HOLD.value
        self.state.current_gesture = "Удерживаем позицию"
        self.state.gesture_detail = "Верните основание ладони в кадр"
        self.state.gesture_color = (77, 184, 255)
        return []

    def _release_existing_actions(
        self,
        observation: GestureObservation,
        now: float,
    ) -> list[MouseCommand]:
        commands: list[MouseCommand] = []
        release_pinch = self.pinch_dragging and observation.pinch_released
        release_compatible_drag = self.drag_requested and not (
            observation.fist or observation.middle_pinch
        )
        if self.state.mouse_pressed and (release_pinch or release_compatible_drag):
            commands.append(MouseCommand(CommandType.LEFT_UP))
            self.state.mouse_pressed = False
            self.pinch_dragging = False
            self.pinch_was_pressed = False
            self.drag_requested = False
            self.pinch_confidence = 0.0
            self.release_feedback_until = now + 0.32
            self.state.release_pulse = now
        return commands

    def set_edge_warning(
        self,
        confidence: float,
        handedness: str,
        release_actions: bool = False,
        now: Optional[float] = None,
    ) -> list[MouseCommand]:
        now = time.monotonic() if now is None else now
        self._dt(now)
        commands: list[MouseCommand] = []
        if release_actions:
            if self.state.mouse_pressed:
                commands.append(MouseCommand(CommandType.LEFT_UP))
                self.state.mouse_pressed = False
            self._reset_actions()
        self.state.hand_visible = True
        self.state.hand_confidence = confidence
        self.state.selected_handedness = handedness
        self.state.edge_warning = True
        self.state.gesture_warning = False
        self.state.current_gesture = "Край камеры"
        self.state.gesture_detail = "Отодвиньте ладонь от края"
        self.state.gesture_color = (77, 184, 255)
        return commands

    def set_gesture_warning(
        self,
        confidence: float,
        handedness: str,
        release_actions: bool = False,
        now: Optional[float] = None,
    ) -> list[MouseCommand]:
        """Keep movement active while clipped fingertips make gestures unsafe."""
        now = time.monotonic() if now is None else now
        self._dt(now)
        commands: list[MouseCommand] = []
        if not self.v_waiting_for_release:
            self.v_progress = 0.0
            self.state.v_progress = 0.0
        if release_actions:
            if self.state.mouse_pressed:
                commands.append(MouseCommand(CommandType.LEFT_UP))
                self.state.mouse_pressed = False
            self._reset_actions()
        self.state.hand_visible = True
        self.state.hand_confidence = confidence
        self.state.selected_handedness = handedness
        self.state.edge_warning = False
        self.state.gesture_warning = True
        self.state.current_gesture = "Жест недоступен"
        self.state.gesture_detail = "Движение курсора остаётся активным"
        self.state.gesture_color = (255, 177, 131)
        return commands

    def update(
        self,
        observation: GestureObservation,
        confidence: float = 1.0,
        handedness: str = "",
        now: Optional[float] = None,
        allow_new_actions: bool = True,
    ) -> list[MouseCommand]:
        now = time.monotonic() if now is None else now
        dt = self._dt(now)
        self.state.hand_visible = True
        self.state.hand_confidence = confidence
        self.state.selected_handedness = handedness
        self.state.edge_warning = False
        self.state.gesture_warning = False
        if not allow_new_actions:
            commands = self._update_toggle(False, dt)
            commands.extend(self._release_existing_actions(observation, now))
            return commands
        commands = self._update_toggle(observation.v_sign, dt)

        if observation.v_sign or self.v_waiting_for_release:
            self.state.current_gesture = "V-жест"
            self.state.gesture_detail = (
                "Уберите жест"
                if self.v_waiting_for_release
                else ("Отпустите для включения" if not self.state.enabled else "Удерживайте для паузы")
            )
            self.state.gesture_color = (255, 125, 71)
            return commands
        if not self.state.enabled:
            self.state.current_gesture = "Управление на паузе"
            self.state.gesture_detail = "Удерживайте V-жест для включения"
            self.state.gesture_color = (77, 184, 255)
            return commands

        self.fist_confidence = update_confidence(
            self.fist_confidence, observation.fist, dt, 0.08, 0.15
        )
        self.middle_drag_confidence = update_confidence(
            self.middle_drag_confidence, observation.middle_pinch, dt, 0.07, 0.14
        )
        was_drag_requested = self.drag_requested
        drag_threshold = (
            self.tuning.drag_confidence_release
            if was_drag_requested or self.state.mouse_pressed
            else self.tuning.drag_confidence_activate
        )
        self.drag_requested = (
            self.fist_confidence >= 0.8 or self.middle_drag_confidence >= drag_threshold
        )
        if self.drag_requested and not was_drag_requested and not self.state.mouse_pressed:
            commands.append(MouseCommand(CommandType.LEFT_DOWN))
            self.state.mouse_pressed = True
        elif not self.drag_requested and was_drag_requested and self.state.mouse_pressed and not self.pinch_dragging:
            commands.append(MouseCommand(CommandType.LEFT_UP))
            self.state.mouse_pressed = False

        if self.drag_requested:
            self.state.current_gesture = "Перетаскивание"
            self.state.gesture_detail = "Кулак" if self.fist_confidence >= 0.8 else "Большой + средний палец"
            self.state.gesture_color = (255, 125, 71)
            return commands

        self.pinch_confidence = update_confidence(
            self.pinch_confidence, observation.pinch_pressed, dt, 0.07, 0.08
        )
        pinch_threshold = (
            self.tuning.click_confidence_release
            if self.pinch_was_pressed
            else self.tuning.click_confidence_activate
        )
        pinch_pressed = self.pinch_confidence >= pinch_threshold
        if observation.pinch_deep and not self.pinch_was_pressed:
            self.pinch_confidence = 1.0
            pinch_pressed = True
        if pinch_pressed and not self.pinch_was_pressed:
            self.pinch_started_at = now
            if not self.state.mouse_pressed:
                commands.append(MouseCommand(CommandType.LEFT_DOWN))
                self.state.mouse_pressed = True
                self.pinch_dragging = True

        effective_pressed = pinch_pressed
        if self.pinch_dragging and not pinch_pressed:
            if self.pinch_release_started_at == 0.0:
                self.pinch_release_started_at = now
            if now - self.pinch_release_started_at < self.tuning.pinch_release_delay:
                effective_pressed = True
        else:
            self.pinch_release_started_at = 0.0

        if self.pinch_was_pressed and not effective_pressed:
            self.pinch_started_at = 0.0
            if self.pinch_dragging:
                if self.state.mouse_pressed:
                    commands.append(MouseCommand(CommandType.LEFT_UP))
                    self.state.mouse_pressed = False
                self.pinch_dragging = False
                self.release_feedback_until = now + 0.32
                self.state.release_pulse = now
        self.pinch_was_pressed = effective_pressed

        if self.pinch_dragging:
            self.state.current_gesture = "Объект захвачен"
            self.state.gesture_detail = "Разожмите пальцы, чтобы отпустить"
            self.state.gesture_color = (255, 125, 71)
            return commands
        if observation.pinch_ready or pinch_pressed:
            self.state.current_gesture = "Щипок"
            self.state.gesture_detail = "Сведите большой и указательный пальцы"
            self.state.gesture_color = (255, 177, 131)
            return commands
        if now < self.release_feedback_until:
            self.state.current_gesture = "Отпущено"
            self.state.gesture_detail = "Объект зафиксирован"
            self.state.gesture_color = (255, 205, 91)
            return commands

        scroll_direction = observation.scroll_direction
        self.scroll_up_confidence = update_confidence(
            self.scroll_up_confidence, scroll_direction == "scroll_up", dt, 0.06, 0.12
        )
        self.scroll_down_confidence = update_confidence(
            self.scroll_down_confidence, scroll_direction == "scroll_down", dt, 0.06, 0.12
        )
        confirmed_direction = (
            "scroll_up"
            if self.scroll_up_confidence >= 0.8
            else "scroll_down"
            if self.scroll_down_confidence >= 0.8
            else None
        )
        if confirmed_direction != self.active_scroll_direction:
            self.active_scroll_direction = confirmed_direction
            self.scroll_accumulator = 0.0
        if confirmed_direction:
            speed = int(
                clamp(
                    self.scroll_speed,
                    self.tuning.scroll_speed_minimum,
                    self.tuning.scroll_speed_maximum,
                )
            )
            self.scroll_accumulator += dt * speed
            amount = int(self.scroll_accumulator + 1e-9)
            if amount:
                self.scroll_accumulator -= amount
                if confirmed_direction == "scroll_down":
                    amount *= -1
                commands.append(MouseCommand(CommandType.SCROLL, amount))
        else:
            self.scroll_accumulator = 0.0

        if scroll_direction:
            self.state.current_gesture = "Прокрутка"
            self.state.gesture_detail = "Вверх" if scroll_direction == "scroll_up" else "Вниз"
            self.state.gesture_color = (255, 177, 131)
        else:
            self.state.current_gesture = "Перемещение"
            self.state.gesture_detail = "Курсор следует за ладонью"
            self.state.gesture_color = (255, 125, 71)
        return commands
