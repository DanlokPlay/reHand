"""Camera preview and live feedback; editable controls live in Settings."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QVBoxLayout, QWidget

from .common import card, label
from .widgets import CursorScreen, VideoWidget
from ..presentation import control_feedback


class ControlPage(QWidget):
    def __init__(self, service):
        super().__init__()
        self.service = service
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(14)
        preview, content = card()
        self.source = label('Камера не подключена', 'sectionTitle')
        self.source.setWordWrap(True)
        content.addWidget(self.source)
        self.video = VideoWidget()
        content.addWidget(self.video, 1)
        self.metrics = label('', 'muted')
        content.addWidget(self.metrics)
        sidebar = QWidget()
        sidebar.setFixedWidth(240)
        side = QVBoxLayout(sidebar)
        side.setContentsMargins(0, 0, 0, 0)
        side.setSpacing(14)
        status, body = card('Состояние')
        self.gesture_status = label('Камера не подключена', 'status')
        self.gesture_status.setWordWrap(True)
        body.addWidget(self.gesture_status)
        self.tracking = label('', 'muted')
        self.button_state = label('', 'muted')
        body.addWidget(self.tracking)
        body.addWidget(self.button_state)
        side.addWidget(status)
        screen, body = card('Курсор')
        self.cursor_screen = CursorScreen(service.screen)
        self.cursor_screen.setMinimumSize(160, 90)
        self.cursor_screen.setFixedHeight(112)
        body.addWidget(self.cursor_screen)
        self.coordinates = label('', 'value')
        self.coordinates.setAlignment(Qt.AlignCenter)
        body.addWidget(self.coordinates)
        self.cursor_action = label('', 'value')
        self.cursor_action.setAlignment(Qt.AlignCenter)
        body.addWidget(self.cursor_action)
        side.addWidget(screen)
        side.addStretch()
        root.addWidget(preview, 1)
        root.addWidget(sidebar)
        self._metrics_at = -1

    def present(self, state):
        service = self.service
        self.video.present(state, service.settings)
        size = state.source_size or ((state.frame.shape[1], state.frame.shape[0]) if state.frame is not None else None)
        self.source.setText(' · '.join(value for value in (
            state.source_name, f'{size[0]} × {size[1]}' if size else '') if value) or 'Камера не подключена')
        now = service.clock()
        cursor = service.cursor_position()
        feedback = control_feedback(state, now)
        self.cursor_screen.present(cursor, feedback.dragging, feedback.clicked)
        self.coordinates.setText(f'X {cursor[0]}   Y {cursor[1]}' if cursor else '—')
        self.cursor_action.setText(feedback.action)
        self.cursor_action.setVisible(bool(feedback.action))
        self.gesture_status.setText(feedback.status)
        self.gesture_status.setToolTip(feedback.hint)
        tracked = {'TRACKED': 'Рука видна', 'LOST': 'Рука не видна', 'PREDICTED': 'Ожидание руки'}
        self.tracking.setText(tracked.get(state.tracking, 'Ожидание руки') if state.ready else '')
        self.button_state.setText('Кнопка нажата' if state.pressed else 'Кнопка отпущена' if state.ready else '')
        if now-self._metrics_at >= .25:
            self._metrics_at = now
            self.metrics.setText(f'Видео {state.camera_fps:.0f} FPS   ·   Распознавание {state.model_fps:.0f} FPS')
            age = f'{state.observation_age_ms:.0f} мс' if state.observation_age_ms is not None else '—'
            self.metrics.setToolTip(f'Возраст данных: {age}\nИсточник точек: MediaPipe')
