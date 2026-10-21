from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QDialog, QHBoxLayout, QTextBrowser, QVBoxLayout

from .common import button, label
from .widgets import CursorScreen, VideoWidget
from ..presentation import control_feedback


class GestureTestDialog(QDialog):
    def __init__(self, service, parent=None):
        super().__init__(parent)
        self.service = service
        self.setWindowTitle('Проверка жестов · reHand')
        self.resize(780, 690)
        self.setMinimumSize(560, 480)
        layout = QVBoxLayout(self)
        header = QHBoxLayout()
        header.addWidget(label('Проверка жестов', 'status'))
        header.addStretch()
        header.addWidget(button('Закрыть', self.accept, 'quiet'))
        layout.addLayout(header)
        layout.addWidget(label('Действия выполняются только в этом окне.', 'muted'))
        self.video = VideoWidget()
        self.video.setMinimumHeight(140)
        layout.addWidget(self.video, 3)
        self.screen = CursorScreen(service.screen, interactive=True)
        self.screen.setMinimumHeight(150)
        layout.addWidget(self.screen, 2)
        row = QHBoxLayout()
        self.action = label('')
        self.action.setWordWrap(True)
        self.coords = label('', 'muted')
        row.addWidget(self.action)
        row.addStretch()
        row.addWidget(self.coords)
        layout.addLayout(row)
        self.scroll = QTextBrowser()
        self.scroll.setMinimumHeight(110)
        self.scroll.setMaximumHeight(180)
        self.scroll.setHtml('<h3>Прокрутка</h3>' + ''.join(f'<p>{n}. Проверка движения списка</p>' for n in range(1, 16)))
        layout.addWidget(self.scroll, 1)
        self.reason = label('', 'muted')
        self.reason.setWordWrap(True)
        layout.addWidget(self.reason)
        self._scroll_steps = self._last_event = self._hits = 0
        self._click_count = 0
        self._previous_click = None
        self._click_pair_at = float('-inf')
        self._scroll_pixels = 0.0
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.timeout.connect(self.refresh_state)
        self.timer.start(16)
        self.finished.connect(self.finish_test)
        self.refresh_state()

    def refresh_state(self):
        state = self.service.latest()
        cursor = self.service.cursor_position()
        self.video.present(state, self.service.settings)
        clicked = state.last_action in ('click', 'double_click') and self.service.clock() - state.last_action_at < .4
        self.screen.present(cursor, state.pressed, clicked)
        self.coords.setText(f'X {cursor[0]}   Y {cursor[1]}' if cursor else 'Недоступно')
        difference = state.scroll_steps - self._scroll_steps
        if difference:
            bar = self.scroll.verticalScrollBar()
            if round(self._scroll_pixels) != bar.value():
                self._scroll_pixels = float(bar.value())
            self._scroll_pixels = max(bar.minimum(), min(bar.maximum(), self._scroll_pixels-difference*45))
            bar.setValue(round(self._scroll_pixels))
        self._scroll_steps = state.scroll_steps
        if state.last_action_at != self._last_event:
            self._last_event = state.last_action_at
            if state.last_action == 'click':
                self._click_count += 1
                previous = self._previous_click
                if (previous is not None and cursor is not None
                        and 0 < state.last_action_at-previous[0] <= getattr(self.service.mouse,'double_click_seconds',.5)
                        and abs(cursor[0]-previous[1][0])<=4 and abs(cursor[1]-previous[1][1])<=4):
                    self._click_pair_at = state.last_action_at
                    self._previous_click = None
                else:
                    self._previous_click = (state.last_action_at,cursor) if cursor is not None else None
            elif state.last_action in ('left_down','left_up','scroll'):
                self._previous_click = None
            if clicked and self.screen.cursor and self.screen.target:
                x, y = self.screen.cursor
                tx, ty = self.screen.target
                if ((x-tx)**2 + (y-ty)**2)**.5 <= .06:
                    self._hits += 1
        actions = {'click': 'Клик', 'double_click': 'Двойной клик', 'left_down': 'Перетаскивание',
                   'left_up': 'Отпущено', 'scroll': f'Прокрутка · {state.scroll_steps:+.1f}'}
        self.action.setText(actions.get(state.last_action, 'Поставьте цель кликом по тестовому экрану') +
                            (' · Два клика подряд' if self.service.clock()-self._click_pair_at<.8 else '')+
                            (f' · Кликов: {self._click_count}' if self._click_count else '')+
                            (f' · Попаданий: {self._hits}' if self._hits else ''))
        self.reason.setText(state.error or state.input_error or control_feedback(state, self.service.clock()).hint)

    def finish_test(self):
        self.timer.stop()
        self.service.end_test()
