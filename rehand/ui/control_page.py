from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QVBoxLayout, QWidget

from .common import SliderField, button, card, label
from .widgets import CursorScreen, VideoWidget
from ..presentation import control_feedback


class ControlPage(QWidget):
    def __init__(self, service, test_callback, setup_callback, addons_callback=None):
        super().__init__()
        self.service = service
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(18)
        preview, content = card()
        self.source = label('Камера не подключена', 'sectionTitle')
        self.source.setWordWrap(True)
        content.addWidget(self.source)
        self.video = VideoWidget()
        content.addWidget(self.video, 1)
        row = QHBoxLayout()
        self.metrics = label('', 'muted')
        row.addWidget(self.metrics, 1)
        self.diagnostics_button = button('Диагностика', self.toggle_details, 'quiet')
        row.addWidget(self.diagnostics_button)
        content.addLayout(row)
        self.details = label('', 'muted')
        self.details.setWordWrap(True)
        self.details.hide()
        content.addWidget(self.details)
        sidebar = QWidget()
        sidebar.setFixedWidth(285)
        side = QVBoxLayout(sidebar)
        side.setContentsMargins(0, 0, 0, 0)
        side.setSpacing(16)
        quick, quick_layout = card()
        quick_layout.addWidget(label('Распознавание','sectionTitle'))
        self.gesture_status = label('Покажите руку','status')
        self.gesture_status.setWordWrap(True)
        quick_layout.addWidget(self.gesture_status)
        self.gesture_hint = label('','muted')
        self.gesture_hint.setWordWrap(True)
        quick_layout.addWidget(self.gesture_hint)
        self.profile_status = label('','muted')
        self.profile_status.setWordWrap(True)
        quick_layout.addWidget(self.profile_status)
        self.setup_button = button('Настроить клик',setup_callback,'primary')
        self.setup_button.setVisible(service.experimental_pinch)
        quick_layout.addWidget(self.setup_button)
        self.test_button = button('Проверить жесты', test_callback,'quiet')
        self.addons_button = button('Надстройки',addons_callback or (lambda:None),'quiet')
        controls = QHBoxLayout()
        controls.setSpacing(4)
        controls.addWidget(self.test_button,1)
        controls.addWidget(self.addons_button)
        quick_layout.addLayout(controls)
        self.addon_summary = label('','muted')
        self.addon_summary.setWordWrap(True)
        quick_layout.addWidget(self.addon_summary)
        side.addWidget(quick)
        scroll_card, scroll_layout = card()
        self.scroll_field = SliderField('Скорость прокрутки', 1, 20, service.settings.scroll_speed,
                                       lambda value: service.set_settings(scroll_speed=value), 'Скорость жестов «лайк» и «дизлайк»')
        scroll_layout.addWidget(self.scroll_field)
        side.addWidget(scroll_card)
        screen = QWidget()
        screen.setObjectName('cardBody')
        screen_layout = QVBoxLayout(screen)
        screen_layout.setContentsMargins(0, 0, 0, 0)
        screen_layout.setSpacing(6)
        header = QHBoxLayout()
        header.addWidget(label('Экран и курсор', 'sectionTitle'), 1)
        self.screen_toggle = button('Скрыть', self.toggle_screen, 'quiet')
        header.addWidget(self.screen_toggle)
        screen_layout.addLayout(header)
        self.screen_body = QWidget()
        self.screen_body.setObjectName('cardBody')
        body = QHBoxLayout(self.screen_body)
        body.setContentsMargins(0, 0, 0, 0)
        self.cursor_screen = CursorScreen(service.screen)
        self.cursor_screen.setMinimumSize(160, 68)
        self.cursor_screen.setFixedHeight(70)
        body.addWidget(self.cursor_screen, 1)
        values = QVBoxLayout()
        self.coordinates = label('', 'value')
        self.coordinates.setAlignment(Qt.AlignCenter)
        values.addWidget(self.coordinates)
        self.cursor_action = label('', 'value')
        self.cursor_action.setAlignment(Qt.AlignCenter)
        values.addWidget(self.cursor_action)
        body.addLayout(values, 1)
        screen_layout.addWidget(self.screen_body)
        self.screen_body.setVisible(service.settings.screen_expanded)
        self.screen_toggle.setText('Скрыть' if service.settings.screen_expanded else 'Показать')
        content.addWidget(screen)
        side.addStretch()
        root.addWidget(preview, 1)
        root.addWidget(sidebar)
        self._metrics_at = -1

    def toggle_details(self):
        self.details.setVisible(not self.details.isVisible())

    def toggle_screen(self):
        expanded = not self.screen_body.isVisible()
        self.screen_body.setVisible(expanded)
        self.screen_toggle.setText('Скрыть' if expanded else 'Показать')
        self.service.set_settings(screen_expanded=expanded)

    def present(self, state):
        service = self.service
        self.video.present(state, service.settings)
        size = state.source_size or ((state.frame.shape[1], state.frame.shape[0]) if state.frame is not None else None)
        self.source.setText(' · '.join(v for v in (state.source_name, f'{size[0]} × {size[1]}' if size else '') if v)
                            or 'Камера не подключена')
        now = service.clock()
        cursor = service.cursor_position()
        feedback = control_feedback(state, now)
        self.cursor_screen.present(cursor, feedback.dragging, feedback.clicked)
        self.coordinates.setText(f'X {cursor[0]}   Y {cursor[1]}' if cursor else 'Курсор недоступен')
        self.cursor_action.setText(feedback.action)
        self.test_button.setEnabled(state.ready and not state.testing)
        self.setup_button.setEnabled(state.ready and not state.testing)
        self.gesture_status.setText(feedback.status)
        self.gesture_hint.setText(feedback.hint)
        self.profile_status.setText(
            'Пробный режим: видимое касание. Для отпускания покажите зазор между большим и указательным.'
            if state.visible_contact else 'Клик настроен для камеры' if state.pinch_profile else
            'Большой + указательный: короткое касание — клик; удержание — перетаскивание.')
        self.scroll_field.present(service.settings.scroll_speed)
        if now-self._metrics_at >= .25:
            self._metrics_at = now
            recognition = 'Ладонь' if state.hand_refiner else 'Распознавание'
            self.metrics.setText(f'Видео {state.camera_fps:.0f} FPS   ·   {recognition} {state.model_fps:.0f} FPS')
            tracking = {'TRACKED': 'рука видна', 'LOST': 'рука не видна', 'PREDICTED': 'ожидание руки'}.get(state.tracking, 'ожидание руки')
            age = f'{state.observation_age_ms:.0f} мс' if state.observation_age_ms is not None else '—'
            self.details.setText(f'{tracking.capitalize()} · Возраст данных {age}\n'
                f'Ввод: {"включён" if state.enabled else "пауза"} · '
                f'Кнопка: {"нажата" if state.pressed else "отпущена"}\n'
                f'Оценка касания: {"неопределённо" if not state.pinch_available else "есть" if state.pinch_observed else "нет"}\n'
                f'Касание: {state.finger_source} · {state.addon_status}\n'
                f'{state.input_error or feedback.hint}')
        self.addons_button.setEnabled(not state.testing)
        active = [name for enabled,name in ((state.hand_refiner,'RTMPose'),(state.finger_flow,'сопровождение')) if enabled]
        self.addons_button.setToolTip(', '.join(active) if active else 'Надстройки выключены')
        self.addon_summary.setText(('Ошибка надстройки · откройте настройки' if state.addon_error else state.addon_status) if active else '')
        self.addon_summary.setToolTip(state.addon_status)
        self.addon_summary.setVisible(bool(active))
