"""One overlay for explicit pinch examples and independent validation."""
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QDialog, QHBoxLayout, QProgressBar, QVBoxLayout

from .common import button, label
from .widgets import VideoWidget


class PinchSetupDialog(QDialog):
    def __init__(self,service,parent=None):
        super().__init__(parent)
        self.service = service
        self.apply_profile = False
        self.setWindowTitle('Настроить щипок · reHand')
        self.setWindowModality(Qt.WindowModal)
        self.resize(840,710)
        self.setMinimumSize(650,560)
        root = QVBoxLayout(self)
        root.setSpacing(12)
        heading = QHBoxLayout()
        heading.addWidget(label('Настроить щипок','pageTitle'),1)
        self.step_label = label('','muted')
        heading.addWidget(self.step_label)
        root.addLayout(heading)
        self.instruction = label('','status')
        self.instruction.setWordWrap(True)
        root.addWidget(self.instruction)
        self.detail = label('','muted')
        self.detail.setWordWrap(True)
        root.addWidget(self.detail)
        self.video = VideoWidget()
        root.addWidget(self.video,1)
        self.progress = QProgressBar()
        self.progress.setRange(0,100)
        self.progress.setTextVisible(False)
        root.addWidget(self.progress)
        self.feedback = label('Действия мышью при настройке приостановлены.','muted')
        self.feedback.setWordWrap(True)
        root.addWidget(self.feedback)
        row = QHBoxLayout()
        self.cancel_button = button('Отмена',self.reject,'quiet')
        row.addWidget(self.cancel_button)
        self.retry_button = button('Записать заново',self.retry,'quiet')
        row.addWidget(self.retry_button)
        row.addStretch()
        self.capture_button = button('Записать · Пробел',service.capture_pinch_example,'primary')
        row.addWidget(self.capture_button)
        self.save_button = button('Сохранить настройку',self.save,'primary')
        row.addWidget(self.save_button)
        root.addLayout(row)
        self.shortcut = QShortcut(QKeySequence('Space'),self)
        self.shortcut.activated.connect(self.capture)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.present)
        self.timer.start(33)
        self.finished.connect(self.finish)
        self.present()

    def capture(self):
        if self.capture_button.isEnabled() and self.capture_button.isVisible():
            self.service.capture_pinch_example()

    def retry(self):
        self.service.end_pinch_setup()
        if not self.service.begin_pinch_setup():
            self.reject()
            return
        self.present()

    def save(self):
        if self.service.pinch_setup_status().can_apply:
            self.apply_profile = True
            self.accept()

    def present(self):
        state = self.service.latest()
        self.video.present(state,self.service.settings)
        status = self.service.pinch_setup_status()
        done = status.step>=4
        self.step_label.setText('Проверка результата' if done else f'Шаг {status.step+1} из 4')
        self.capture_button.setVisible(not done)
        self.capture_button.setEnabled(status.hand_visible and not status.recording)
        self.save_button.setVisible(done)
        self.save_button.setEnabled(status.can_apply)
        self.retry_button.setVisible(done and not status.training)
        self.progress.setValue(round(status.progress*100))
        self.progress.setVisible(status.recording or status.training)
        self.progress.setRange(0,0 if status.training else 100)
        if done:
            self.instruction.setText('Проверяем результат…' if status.training else
                                     'Настройка готова' if status.can_apply else 'Запись нужно повторить')
            self.detail.setText('Проверяем сжатие и отсутствие ложных нажатий.' if status.training else
                                'После сохранения можно проверить короткие и двойные щипки.' if status.can_apply else
                                'Пальцы должны быть видны при сжатии и раскрытии.')
        else:
            closed = status.step%2==1
            self.instruction.setText('Соедините большой и указательный пальцы' if closed else
                                     'Слегка раскройте большой и указательный пальцы')
            pose = 'Обычное положение кисти.' if status.step<2 else 'Поверните кисть в положение, где щипок пропускается.'
            self.detail.setText(pose+' '+('Удерживайте касание.' if closed else 'Раскройте так, как между двумя кликами.')+
                ' Нажмите «Записать» или Пробел, затем 4 секунды немного поворачивайте кисть, сохраняя положение пальцев.')
        if state.error or status.message:
            feedback = state.error or status.message
        elif status.recording:
            feedback = f'Записываем · {status.samples} примеров'
        elif not status.hand_visible and not done:
            feedback = 'Покажите кисть в кадре'
        else:
            feedback = 'Системная мышь приостановлена. Сохраняются только числовые признаки руки.'
        self.feedback.setText(feedback)

    def finish(self):
        self.timer.stop()
        self.service.end_pinch_setup(apply=self.apply_profile)
