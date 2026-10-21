from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QHBoxLayout, QScrollArea, QVBoxLayout, QWidget
from .common import button, label


class SettingsDialog(QDialog):
    def __init__(self, service, camera, settings, parent):
        super().__init__(parent)
        self.service, self.camera = service, camera
        self.settings = settings
        self.setWindowTitle('Настройки · reHand')
        self.setWindowModality(Qt.WindowModal)
        self.resize(820, 660)
        self.setMinimumSize(700, 500)
        root = QVBoxLayout(self)
        root.addWidget(label('Настройки', 'pageTitle'))
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        columns = QHBoxLayout(body)
        columns.addWidget(camera.advanced_panel, 1)
        controls = QWidget()
        controls_layout = QVBoxLayout(controls)
        controls_layout.setContentsMargins(0,0,0,0)
        controls_layout.addWidget(settings)
        controls_layout.addWidget(settings.advanced_panel)
        controls_layout.addStretch()
        columns.addWidget(controls, 1)
        camera.advanced_panel.show()
        settings.advanced_panel.show()
        scroll.setWidget(body)
        root.addWidget(scroll, 1)
        footer = QHBoxLayout()
        self.feedback = label('', 'error')
        self.feedback.setWordWrap(True)
        footer.addWidget(self.feedback, 1)
        self.cancel_button = button('Отменить', self.cancel_draft, 'quiet')
        footer.addWidget(self.cancel_button)
        self.apply_button = button('Применить камеру', self.apply_camera, 'primary')
        footer.addWidget(self.apply_button)
        footer.addWidget(button('Закрыть', self.accept, 'quiet'))
        root.addLayout(footer)
        self.finished.connect(lambda _: service.end_configuration())

    def cancel_draft(self):
        self.camera.cancel_draft()
        self.present(self.service.latest())

    def done(self,result):
        self.camera.close_editor()
        self.settings.close_editor()
        super().done(result)

    def apply_camera(self):
        self.camera.apply_camera()
        self.present(self.service.latest())

    def present(self, state):
        self.apply_button.setEnabled(self.camera.draft.dirty and not self.service.connecting)
        self.cancel_button.setVisible(self.camera.draft.dirty)
        self.feedback.setText(state.error or state.notice or ('Изменения камеры ещё не применены' if self.camera.draft.dirty else ''))
