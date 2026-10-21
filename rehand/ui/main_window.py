"""One main screen with settings, help and gesture overlays."""
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QApplication, QHBoxLayout, QMainWindow, QVBoxLayout, QWidget
from .camera_page import CameraPage
from .common import button, label
from .control_page import ControlPage
from .gesture_test import GestureTestDialog
from .help import HelpDialog
from .hotkey import PauseHotkey
from .settings_page import SettingsPage
from .settings_dialog import SettingsDialog
from .pinch_setup import PinchSetupDialog
from .addons import AddonsDialog
from .style import STYLE


class MainWindow(QMainWindow):
    def __init__(self, service, *, register_hotkey=True):
        super().__init__()
        self.service = service
        self.setWindowTitle('reHand')
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.setMinimumSize(900, 640)
        self.resize(1180, 780)
        self.setStyleSheet(STYLE)
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(12)
        header = QHBoxLayout()
        header.setSpacing(8)
        header.addWidget(label('reHand', 'brand'))
        self.status = label('Запуск', 'statusBadge')
        self.status.setWordWrap(True)
        self.status.setMaximumWidth(270)
        header.addSpacing(16)
        header.addWidget(self.status)
        header.addStretch()
        self.pause_button = button('Включить управление', service.toggle, 'primary')
        self.pause_button.setToolTip('Ctrl + Alt + Space')
        header.addWidget(self.pause_button)
        self.settings_button = button('Настройки', self.show_settings, 'quiet')
        header.addWidget(self.settings_button)
        self.help_button = button('FAQ', self.show_help, 'quiet')
        self.help_button.setAccessibleName('Помощь')
        header.addWidget(self.help_button)
        root.addLayout(header)
        self.notice = label('', 'error')
        self.notice.setWordWrap(True)
        root.addWidget(self.notice)
        self.camera_page = CameraPage(service)
        root.addWidget(self.camera_page)
        self.settings_page = SettingsPage(service)
        self.control_page = ControlPage(service, self.show_test, self.show_pinch_setup,self.show_addons)
        root.addWidget(self.control_page, 1)
        self.settings_dialog = SettingsDialog(service, self.camera_page, self.settings_page, self)
        self.camera_page.manualRequested.connect(self.show_settings)
        self.pinch_dialog = None
        self.test_dialog = None
        self.addons_dialog = None
        self.help_dialog = HelpDialog(self)
        self.help_dialog.finished.connect(lambda _:service.end_configuration())
        self.hotkey = PauseHotkey(QApplication.instance(), service.toggle) if register_hotkey else None
        self.hotkey_notice = label('', 'muted')
        if self.hotkey and not self.hotkey.registered:
            self.hotkey_notice.setText('Горячая клавиша занята. Пауза доступна кнопкой и V-жестом.')
        self.hotkey_notice.setVisible(bool(self.hotkey_notice.text()))
        root.addWidget(self.hotkey_notice)
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.timeout.connect(self.refresh_state)
        self.timer.start(33)
        self.refresh_state()

    def refresh_state(self):
        if self.isMinimized():
            return
        state = self.service.latest()
        self.status.setText('Проверка жестов' if state.testing else 'Нет подключения к камере' if state.error else
                            state.stage if not state.ready else 'Управление включено' if state.enabled else 'На паузе')
        self.pause_button.setText('Пауза' if state.enabled else 'Включить управление')
        self.pause_button.setEnabled(state.ready and not state.testing)
        message = state.input_error or ('Выберите камеру или нажмите «Повторить»' if state.error else '')
        self.notice.setText(message)
        self.notice.setVisible(bool(message))
        if QApplication.activeModalWidget() is None:
            self.control_page.present(state)
        self.settings_page.present(state)
        self.camera_page.present(state)
        if self.settings_dialog.isVisible():
            self.settings_dialog.present(state)

    def show_test(self):
        if self.test_dialog is not None:
            self.test_dialog.raise_()
            return
        if self.service.begin_test():
            dialog = GestureTestDialog(self.service, self)
            self.test_dialog = dialog
            dialog.finished.connect(lambda: self._finish_overlay('test_dialog',dialog))
            dialog.open()

    def show_pinch_setup(self):
        if self.pinch_dialog is not None:
            self.pinch_dialog.raise_()
            return
        if self.service.begin_pinch_setup():
            dialog = PinchSetupDialog(self.service,self)
            self.pinch_dialog = dialog
            dialog.finished.connect(lambda: self._finish_overlay('pinch_dialog',dialog))
            dialog.open()

    def show_addons(self):
        if self.addons_dialog is not None:
            self.addons_dialog.raise_()
            return
        self.service.begin_configuration()
        dialog = AddonsDialog(self.service,self)
        self.addons_dialog = dialog
        dialog.finished.connect(lambda:self._finish_overlay('addons_dialog',dialog))
        dialog.open()

    def _finish_overlay(self, name, dialog):
        setattr(self,name,None)
        dialog.deleteLater()

    def show_settings(self):
        if not self.settings_dialog.isVisible():
            self.service.begin_configuration()
            self.settings_dialog.present(self.service.latest())
            self.settings_dialog.open()

    def show_help(self):
        if not self.help_dialog.isVisible():
            self.service.begin_configuration()
            self.help_dialog.open()

    def closeEvent(self, event):
        self.timer.stop()
        self.settings_dialog.close()
        self.help_dialog.close()
        if self.pinch_dialog is not None:
            self.pinch_dialog.close()
        if self.test_dialog is not None:
            self.test_dialog.close()
        if self.addons_dialog is not None:
            self.addons_dialog.close()
        if self.hotkey:
            self.hotkey.close()
        self.service.close()
        event.accept()
