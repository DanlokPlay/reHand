from __future__ import annotations

from ..clock import monotonic
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from ..config import HAND_TUNING, TRACKING_TUNING, HandTuning
from ..state import HandControlState
from .gestures import GestureObservation, clamp
from .drag_contact import DragContactWatch
from .session import TrackingState


class CommandType(str, Enum):
    LEFT_DOWN = "left_down"
    LEFT_UP = "left_up"
    CLICK = "click"
    DOUBLE_CLICK = "double_click"
    SCROLL = "scroll"


class PinchState(str, Enum):
    OPEN = "OPEN"
    PENDING = "PENDING"
    DRAGGING = "DRAGGING"
    RELEASING = "RELEASING"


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
        self.pinch_confidence = 0.0
        self.pinch_started_at: Optional[float] = None
        self.pinch_contact_at: Optional[float] = None
        self.pinch_release_started_at = 0.0
        self.pinch_release_sample_at = None
        self.require_measured_drag_release = False
        self.preserve_drag_on_finger_loss = False
        self.drag_contact = DragContactWatch(tuning.pinch_occlusion_grace)
        self.pinch_unavailable_since = 0.0
        self.pinch_was_pressed = False
        self.pinch_dragging = False
        self.pinch_state = PinchState.OPEN
        self.active_scroll_direction: Optional[str] = None
        self.last_scroll_sample_at = None
        self.scroll_supported = False
        self.release_feedback_until = 0.0
        self.last_click_at = 0.0
        self.last_double_click_at = 0.0
        self.scroll_speed = tuning.scroll_speed

    @property
    def pinch_rearm_required(self) -> bool:
        return self.drag_contact.requires_open

    @property
    def pointer_motion_allowed(self) -> bool:
        # A brief false V classification must not freeze the cursor while the
        # user is simply moving their hand. Pause takes effect only after the
        # full hold gesture has toggled enabled.
        # Scrolling changes the wheel action, not permission to move the palm.
        return self.state.enabled and not self.v_waiting_for_release

    def _dt(self, now: float) -> float:
        if self.last_update_at is None:
            self.last_update_at = now
            return 0.0
        dt = clamp(now - self.last_update_at, 0.001, 0.1)
        self.last_update_at = now
        return dt

    def _reset_pinch_hold(self):
        self.pinch_started_at = self.pinch_contact_at = None

    def _pinch_hold_ready(self, observation, now):
        contact = observation.pinch_pressed if observation.pinch_contact is None else observation.pinch_contact
        if not contact or not observation.pinch_available:
            self._reset_pinch_hold()
            return False
        if (self.pinch_started_at is None or self.pinch_contact_at is None
                or now-self.pinch_contact_at > TRACKING_TUNING.predicted_landmark_age):
            self.pinch_started_at = now
        self.pinch_contact_at = now
        return now-self.pinch_started_at >= self.tuning.pinch_drag_hold_seconds

    def _reset_actions(self) -> None:
        self.drag_contact.reset()
        self.pinch_confidence = 0.0
        self._reset_pinch_hold()
        self.pinch_release_started_at = 0.0
        self.pinch_release_sample_at = None
        self.pinch_unavailable_since = 0.0
        self.pinch_was_pressed = False
        self.pinch_dragging = False
        self.pinch_state = PinchState.OPEN
        self._stop_scroll()

    def _stop_scroll(self):
        self.active_scroll_direction = None
        self.last_scroll_sample_at = None
        self.scroll_supported = False

    @property
    def scroll_rate(self) -> int:
        if not self.pointer_motion_allowed or not self.scroll_supported or not self.active_scroll_direction:
            return 0
        speed = int(clamp(self.scroll_speed, self.tuning.scroll_speed_minimum,
                          self.tuning.scroll_speed_maximum))
        return -speed if self.active_scroll_direction == 'scroll_down' else speed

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
        now = monotonic() if now is None else now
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
        now = monotonic() if now is None else now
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
        now = monotonic() if now is None else now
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

    def set_edge_warning(
        self,
        confidence: float,
        handedness: str,
        release_actions: bool = False,
        now: Optional[float] = None,
    ) -> list[MouseCommand]:
        now = monotonic() if now is None else now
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
        now = monotonic() if now is None else now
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
        pinch_available: bool = True,
        preserve_pending: bool = False,
    ) -> list[MouseCommand]:
        now = monotonic() if now is None else now
        dt = self._dt(now)
        self.state.hand_visible = True
        self.state.hand_confidence = confidence
        self.state.selected_handedness = handedness
        self.state.edge_warning = False
        self.state.gesture_warning = False
        if not allow_new_actions:
            return self._update_toggle(False, dt)
        # Finish a click or drag before a transient V classification can pause
        # control and swallow its release.
        v_sign = (
            observation.v_sign
            and self.pinch_state == PinchState.OPEN
            and not observation.pinch_pressed
        )
        commands = self._update_toggle(v_sign, dt)

        if v_sign or self.v_waiting_for_release:
            self._stop_scroll()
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

        if self.preserve_drag_on_finger_loss:
            if self.drag_contact.update(observation, now, available=pinch_available,
                                        held=self.state.mouse_pressed):
                if self.state.mouse_pressed:
                    commands.append(MouseCommand(CommandType.LEFT_UP))
                    self.state.mouse_pressed = False
                self._reset_actions()
                self.release_feedback_until = now + .32
                self.state.release_pulse = now
            if self.pinch_rearm_required:
                self._stop_scroll()
                self.state.gesture_warning = True
                self.state.current_gesture = 'Раскройте пальцы'
                self.state.gesture_detail = 'Захват отпущен · раскройте пальцы для нового щипка'
                self.state.gesture_color = (255, 177, 131)
                return commands

        pinch_pressed = bool(observation.pinch_pressed)
        if not pinch_available:
            if self.require_measured_drag_release:
                self.pinch_release_started_at = 0.0
                self.pinch_release_sample_at = None
                if self.pinch_state == PinchState.RELEASING:
                    self.pinch_state = PinchState.DRAGGING
            if self.pinch_state == PinchState.PENDING:
                # A refiner can briefly lose the tips across a pose transition.
                # GestureEngine bounds that ambiguity; only a measured opening
                # may finish the retained tap. Missing contact cannot age a drag.
                if not preserve_pending or not observation.pinch_pressed:
                    self.pinch_state = PinchState.OPEN
                self._reset_pinch_hold()
            elif self.pinch_state in (PinchState.DRAGGING, PinchState.RELEASING):
                if self.pinch_unavailable_since == 0.0:
                    self.pinch_unavailable_since = now
                elif (not self.preserve_drag_on_finger_loss and
                    now - self.pinch_unavailable_since
                    >= self.tuning.pinch_visibility_grace
                ):
                    if self.state.mouse_pressed:
                        commands.append(MouseCommand(CommandType.LEFT_UP))
                        self.state.mouse_pressed = False
                    self.pinch_dragging = False
                    self.pinch_state = PinchState.OPEN
                    self._reset_pinch_hold()
                    self.pinch_release_started_at = 0.0
                    self.release_feedback_until = now + 0.32
                    self.state.release_pulse = now
        else:
            self.pinch_unavailable_since = 0.0
            if self.pinch_state == PinchState.OPEN and pinch_pressed:
                self.pinch_state = PinchState.PENDING
                self._reset_pinch_hold()
                self._pinch_hold_ready(observation, now)
                self.pinch_release_started_at = 0.0
            elif self.pinch_state == PinchState.PENDING:
                if not pinch_pressed:
                    if observation.pinch_released:
                        # A confirmed open/close cycle needs no extra time gate.
                        commands.append(MouseCommand(CommandType.CLICK))
                        self.release_feedback_until = now + 0.32
                        self.state.release_pulse = now
                    self.pinch_state = PinchState.OPEN
                    self._reset_pinch_hold()
                elif self._pinch_hold_ready(observation, now):
                    commands.append(MouseCommand(CommandType.LEFT_DOWN))
                    self.state.mouse_pressed = True
                    self.pinch_dragging = True
                    self.pinch_state = PinchState.DRAGGING
            elif (self.pinch_state == PinchState.DRAGGING and not pinch_pressed
                  and (not self.require_measured_drag_release or observation.pinch_released)):
                self.pinch_state = PinchState.RELEASING
                self.pinch_release_started_at = now
                self.pinch_release_sample_at = now
            elif self.pinch_state == PinchState.RELEASING:
                if pinch_pressed or (self.require_measured_drag_release and not observation.pinch_released):
                    self.pinch_state = PinchState.DRAGGING
                    self.pinch_release_started_at = 0.0
                    self.pinch_release_sample_at = None
                else:
                    if (self.require_measured_drag_release and self.pinch_release_sample_at is not None
                            and now-self.pinch_release_sample_at > TRACKING_TUNING.tracked_landmark_age):
                        self.pinch_release_started_at = now
                    self.pinch_release_sample_at = now
                    if now-self.pinch_release_started_at >= self.tuning.pinch_release_delay:
                        if self.state.mouse_pressed:
                            commands.append(MouseCommand(CommandType.LEFT_UP))
                            self.state.mouse_pressed = False
                        self.pinch_dragging = False
                        self.pinch_state = PinchState.OPEN
                        self._reset_pinch_hold()
                        self.pinch_release_started_at = 0.0
                        self.pinch_release_sample_at = None
                        self.release_feedback_until = now + 0.32
                        self.state.release_pulse = now

        self.pinch_was_pressed = self.pinch_state != PinchState.OPEN
        self.pinch_confidence = 1.0 if self.pinch_was_pressed else 0.0

        if self.pinch_state != PinchState.OPEN or observation.pinch_ready or pinch_pressed or now < self.release_feedback_until:
            self._stop_scroll()
        if self.pinch_state in (PinchState.DRAGGING, PinchState.RELEASING):
            self.state.current_gesture = "Объект захвачен"
            self.state.gesture_detail = ("Захват сохраняется · раскройте пальцы в кадре"
                                         if not pinch_available else "Разожмите пальцы, чтобы отпустить")
            self.state.gesture_color = (255, 125, 71)
            return commands
        if self.pinch_state == PinchState.PENDING:
            self.state.current_gesture = "Щипок"
            self.state.gesture_detail = "Коротко — клик, удержание — захват"
            self.state.gesture_color = (255, 177, 131)
            return commands
        if observation.pinch_ready or pinch_pressed:
            self.state.current_gesture = "Щипок"
            self.state.gesture_detail = "Большой + указательный"
            self.state.gesture_color = (255, 177, 131)
            return commands
        if now < self.release_feedback_until:
            self.state.current_gesture = "Отпущено"
            self.state.gesture_detail = "Объект зафиксирован"
            self.state.gesture_color = (255, 205, 91)
            return commands

        scroll_direction = observation.scroll_direction
        # GestureEngine has already confirmed direction from fresh camera
        # samples. Smoothing it again here made scrolling slow to start.
        confirmed_direction = scroll_direction
        supported = bool(scroll_direction) if observation.scroll_measured is None else observation.scroll_measured
        self.active_scroll_direction = confirmed_direction
        self.last_scroll_sample_at = now
        self.scroll_supported = bool(confirmed_direction and supported)

        if scroll_direction:
            self.state.current_gesture = "Прокрутка"
            self.state.gesture_detail = "Вверх" if scroll_direction == "scroll_up" else "Вниз"
            self.state.gesture_color = (255, 177, 131)
        else:
            self.state.current_gesture = "Перемещение"
            self.state.gesture_detail = "Курсор следует за ладонью"
            self.state.gesture_color = (255, 125, 71)
        return commands
