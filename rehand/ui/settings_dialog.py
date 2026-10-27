"""One settings window for video and interaction."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QHBoxLayout, QScrollArea, QVBoxLayout, QWidget
from .common import button, label


class SettingsDialog(QDialog):
    def __init__(self, service, camera, settings, parent):
        super().__init__(parent)
        self.service, self.camera, self.settings = service, camera, settings
        self.setWindowTitle('Настройки · reHand')
        self.setWindowModality(Qt.WindowModal)
        self.resize(1000, 820)
        self.setMinimumSize(800, 500)
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 14, 18, 14)
        root.addWidget(label('Настройки', 'pageTitle'))
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        body = QWidget()
        columns = QHBoxLayout(body)
        columns.setContentsMargins(0, 0, 8, 0)
        columns.setSpacing(14)
        left = QVBoxLayout()
        left.addWidget(camera)
        left.addStretch()
        columns.addLayout(left, 1)
        right = QVBoxLayout()
        right.setSpacing(12)
        right.addWidget(settings)
        right.addWidget(settings.advanced_panel)
        right.addStretch()
        columns.addLayout(right, 1)
        self.scroll.setWidget(body)
        root.addWidget(self.scroll, 1)
        footer = QHBoxLayout()
        self.test_button = button('Проверить жесты', parent.show_test, 'quiet')
        footer.addWidget(self.test_button)
        self.setup_button = button('Настроить клик', parent.show_pinch_setup, 'quiet')
        self.setup_button.setVisible(service.experimental_pinch)
        footer.addWidget(self.setup_button)
        footer.addStretch()
        footer.addWidget(button('Готово', self.accept, 'primary'))
        root.addLayout(footer)
        self.finished.connect(lambda _: service.end_configuration())

    def done(self, result):
        self.camera.close_editor()
        self.settings.close_editor()
        self.camera.cancel_draft()
        super().done(result)

    def present(self, state):
        self.test_button.setEnabled(state.ready and not state.testing)
        self.setup_button.setEnabled(state.ready and not state.testing)
