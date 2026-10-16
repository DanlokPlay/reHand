from PySide6.QtCore import QPointF, QRectF, Qt
import os
from pathlib import Path

from PySide6.QtGui import QColor, QFont, QFontDatabase, QPainter, QPen
from PySide6.QtWidgets import QApplication, QComboBox, QHBoxLayout

from rehand.ui.dialogs import GestureTestDialog, SettingsDialog, button, label
from rehand.ui.style import STYLE
from rehand.ui.widgets import CursorScreen
from .live_tasks import DoubleClickRules, TaskState


class TaskScreen(CursorScreen):
    def __init__(self,screen,task):
        super().__init__(screen,interactive=True)
        self.task_state = task
        self.target = task.target
        self.targetChanged.connect(self.set_target)

    def set_target(self,target):
        self.task_state.target = target
        self.task_state.first_click = None

    def paintEvent(self,event):
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        rect = self.screen_rect()
        def box(center,width,height):
            p = QPointF(rect.left()+center[0]*rect.width(),rect.top()+center[1]*rect.height())
            w,h = width/self.screen.width*rect.width(),height/self.screen.height*rect.height()
            return QRectF(p.x()-w/2,p.y()-h/2,w,h)
        if self.task_state.task == 'drag':
            painter.setPen(QPen(QColor('#e6bd74'),2))
            painter.setBrush(QColor(230,189,116,25))
            painter.drawRoundedRect(box(self.target,150,150),4,4)
            painter.setPen(QPen(QColor('#83c5f5'),2))
            painter.setBrush(QColor(131,197,245,65))
            painter.drawRoundedRect(box(self.task_state.object,100,80),3,3)
        else:
            painter.setPen(QPen(QColor('#e6bd74'),2))
            painter.setBrush(Qt.NoBrush)
            painter.drawRect(box(self.target,40,40))


class LiveTestDialog(GestureTestDialog):
    def __init__(self,service,parent=None,*,rules=None):
        font = Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts/segoeui.ttf'
        if font.is_file():
            QFontDatabase.addApplicationFont(str(font))
        QApplication.instance().setFont(QFont('Segoe UI',10))
        self.configuring = False
        super().__init__(service,parent)
        self.setWindowTitle('reHand · Живая проверка')
        self.setStyleSheet(STYLE)
        self.setMinimumSize(760,600)
        self.resize(980,780)
        controls = QHBoxLayout()
        self.mode_selector = QComboBox()
        self.mode_selector.addItem('Исходный','original')
        self.mode_selector.addItem('Пробный','trial')
        self.task_selector = QComboBox()
        self.task_selector.addItem('Клик','click')
        self.task_selector.addItem('Двойной клик','double')
        self.task_selector.addItem('Перенос','drag')
        controls.addWidget(self.mode_selector)
        controls.addWidget(self.task_selector)
        controls.addStretch()
        controls.addWidget(button('Источник',self.show_settings,'quiet'))
        controls.addWidget(button('Повторить',self.reset_task,'quiet'))
        self.layout().insertLayout(1,controls)
        self.metrics = label('','muted')
        self.layout().insertWidget(3,self.metrics)
        self.task_state = TaskState(service.screen,rules or DoubleClickRules.windows())
        previous = self.screen
        self.screen = TaskScreen(service.screen,self.task_state)
        self.layout().replaceWidget(previous,self.screen)
        previous.hide()
        previous.deleteLater()
        self.instruction = label('Наведитесь на квадрат и сделайте короткий щипок.','muted')
        self.instruction.setWordWrap(True)
        self.layout().insertWidget(6,self.instruction)
        self.score = label('')
        self.layout().insertWidget(7,self.score)
        # The task has its own scoring; the old large scrolling example is hidden.
        self.scroll.hide()
        self.coords.hide()
        self.action.hide()
        self.last_input_sequence = 0
        self.input_mouse = None
        self.mode_selector.currentIndexChanged.connect(self.change_mode)
        self.task_selector.currentIndexChanged.connect(self.reset_task)
        self.task_selector.setCurrentIndex(1)
        self.mode_selector.setCurrentIndex(1)
        self.refresh_state()

    def change_mode(self):
        self.service.set_mode(self.mode_selector.currentData())
        self.reset_task(reset_input=False)

    def reset_task(self,*_,reset_input=True):
        if reset_input:
            self.service.set_mode(self.service.mode)
        if self.service.virtual:
            self.service.virtual.release_all()
            self.service.virtual.discard_history()
        self.task_state.reset(self.task_selector.currentData())
        self.screen.target = self.task_state.target
        self._hits = 0
        self.instruction.setText({'click':'Наведитесь на квадрат. Короткий щипок большим и указательным — клик.',
            'double':('Один щипок большим и средним, затем разожмите. Указательный держите свободно.'
                      if self.service.mode == 'trial' else 'Сделайте два коротких щипка большим и указательным над квадратом.'),
            'drag':'Удерживайте щипок над синим объектом, перенесите в жёлтую область и разожмите.'}[self.task_state.task])
        self.screen.update()

    def show_settings(self):
        self.configuring = True
        self.service.begin_configuration()
        try:
            SettingsDialog(self.service,self).exec()
        finally:
            self.service.end_configuration()
            self.configuring = False
            # Configuration intentionally pauses input. Start a new local test
            # after it closes, including when the source is still reconnecting.
            self.service.end_test()
            self.reset_task()

    def refresh_state(self):
        if not hasattr(self,'mode_selector'):
            return super().refresh_state()
        state = self.service.latest()
        if state.ready and not state.testing and not self.configuring and not self.service.closed:
            self.service.begin_test()
        super().refresh_state()
        state = self.service.latest()
        self.metrics.setText(f'Камера {state.camera_fps:.0f} FPS   ·   Распознавание {state.model_fps:.0f} FPS' +
                             (f'   ·   Задержка {state.observation_age_ms:.0f} мс' if state.observation_age_ms is not None else ''))
        mouse = self.service.virtual
        if mouse is not self.input_mouse:
            self.input_mouse = mouse
            self.last_input_sequence = 0
            self.task_state.reset()
            self.screen.target = self.task_state.target
        if mouse:
            for event in mouse.since(self.last_input_sequence):
                self.last_input_sequence = event.sequence
                self.task_state.event(event)
            self.task_state.motion(mouse.position())
        self.score.setText(f'Успешно: {self.task_state.successes}   ·   Попыток: {self.task_state.attempts}' +
                           (f'   ·   {self.task_state.message}' if self.task_state.message else ''))
        reason = state.error or state.input_error or ('Рука не видна' if state.tracking == 'LOST' else '')
        if self.service.mode == 'trial' and self.service.pipeline and not reason:
            middle = self.service.pipeline.middle.output
            if middle.locked:
                reason = 'Разожмите большой и средний' if middle.stage != 'ARMING' else 'Щипок средним'
            elif middle.stage == 'BLOCKED' and self.task_state.task == 'double' and state.tracking == 'TRACKED':
                reason = 'Перед щипком разведите большой, указательный и средний'
        self.reason.setText(reason)
        self.screen.update()
