from __future__ import annotations

from dataclasses import dataclass

from .hand.cursor import ScreenRect


@dataclass(frozen=True)
class Snapshot:
    generation: int = 0
    stage: str = 'Запуск'
    error: str = ''
    notice: str = ''
    ready: bool = False
    enabled: bool = False
    testing: bool = False
    source_name: str = ''
    frame: object = None
    full_frame: object = None
    frame_sequence: int = 0
    frame_timestamp: float | None = None
    landmarks: tuple[tuple[float, float], ...] = ()
    tracking: str = 'LOST'
    action: str = ''
    scroll_reason: str = ''
    camera_fps: float = 0
    model_fps: float = 0
    observation_age_ms: float | None = None
    cursor: tuple[int, int] | None = None
    pressed: bool = False
    last_action: str = ''
    last_action_at: float = 0
    scroll_steps: float = 0.0
    input_error: str = ''
    source_size: tuple[int, int] | None = None
    pinch_observed: bool = False
    pinch_available: bool = False
    pinch_phase: str = 'OPEN'
    pinch_rearm_required: bool = False
    pinch_profile: bool = False
    visible_contact: bool = False
    hand_refiner: bool = False
    finger_flow: bool = False
    addon_status: str = 'Надстройки выключены'
    addon_error: bool = False
    finger_source: str = 'MediaPipe'
    finger_status: str = ''
    finger_landmarks: tuple[tuple[float,float], ...] = ()
    finger_predicted: bool = False
    finger_age_ms: float | None = None
    pinch_probability: float | None = None
    hand_size_pixels: float = 0.0
    recognition_hint: str = ''


def recognition_hint(tracking, age_ms, available, hand_size, brightness, phase, *, rearm_required=False):
    if tracking == 'LOST':
        return 'Покажите кисть в кадре'
    if age_ms is None or age_ms>90:
        return 'Распознавание задерживается'
    if rearm_required:
        return 'Кнопка отпущена · разомкните пальцы перед новым нажатием'
    if not available:
        if phase in ('DRAGGING', 'RELEASING'):
            return 'Кнопка удерживается · разомкните пальцы в кадре'
        return 'Верните большой и указательный пальцы в кадр'
    if hand_size and hand_size<65:
        return 'Поднесите кисть ближе к камере'
    if brightness is not None and brightness<35:
        return 'Добавьте свет на кисть'
    if phase == 'PENDING':
        return 'Разомкните пальцы для клика или удерживайте для перетаскивания'
    if phase in ('DRAGGING','RELEASING'):
        return 'Перемещайте ладонь · раскройте пальцы для отпускания'
    return 'Рука видна'


@dataclass(frozen=True)
class ControlFeedback:
    status: str
    hint: str
    action: str = ''
    dragging: bool = False
    clicked: bool = False


def control_feedback(state: Snapshot, now: float) -> ControlFeedback:
    """Describe allowed actions and actual input, not raw finger detection."""
    if not state.ready:
        return ControlFeedback('Подключите камеру', state.error or state.recognition_hint)
    if not state.enabled:
        return ControlFeedback('На паузе', 'Нажмите «Включить управление» сверху. Действия сейчас отключены.')
    if state.tracking == 'LOST':
        return ControlFeedback('Рука не видна', state.recognition_hint)
    recent = 0 <= now-state.last_action_at < .4
    if recent and state.last_action in ('click', 'double_click'):
        label = 'Двойной клик' if state.last_action == 'double_click' else 'Клик'
        return ControlFeedback(label, 'Нажатие выполнено', label, clicked=True)
    if state.pressed:
        return ControlFeedback('Перетаскивание', state.recognition_hint,
                               'Перетаскивание', dragging=True)
    if state.pinch_rearm_required:
        return ControlFeedback('Разомкните пальцы', state.recognition_hint)
    if state.pinch_phase == 'PENDING':
        return ControlFeedback('Клик при отпускании',
            'Разомкните пальцы для клика. Продолжайте удерживать для перетаскивания.')
    if recent and state.last_action == 'scroll':
        return ControlFeedback('Прокрутка', state.recognition_hint, 'Прокрутка')
    return ControlFeedback('Управление курсором', state.recognition_hint)


def normalized_cursor(position, screen: ScreenRect):
    if position is None or screen.width <= 0 or screen.height <= 0:
        return None
    x, y = position
    if not screen.left <= x < screen.left + screen.width or not screen.top <= y < screen.top + screen.height:
        return None
    return ((x - screen.left) / max(1, screen.width - 1),
            (y - screen.top) / max(1, screen.height - 1))


class ActionLabel:
    def __init__(self):
        self.current = self.candidate = ''
        self.since = 0.0

    def update(self, value, now, *, immediate=False):
        if immediate:
            self.current = self.candidate = value
            self.since = now
        elif value != self.candidate:
            self.candidate, self.since = value, now
        elif now - self.since >= .15:
            self.current = value
        return self.current
