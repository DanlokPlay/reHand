from __future__ import annotations

import os
import sys

from PySide6.QtCore import QTimer
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QApplication
from screeninfo import get_monitors

from .application import ApplicationService
from .hand.cursor import ScreenRect
from .mouse import MouseController
from .ui.main_window import MainWindow
from .virtual_mouse import VirtualMouse


def select_primary_monitor(monitors):
    return next((monitor for monitor in monitors if getattr(monitor, 'is_primary', False)), monitors[0])


def run():
    visible_contact = '--visible-contact' in sys.argv
    application = QApplication.instance() or QApplication(sys.argv)
    application.setApplicationName('reHand')
    application.setFont(QFont('Segoe UI', 10))
    primary = select_primary_monitor(get_monitors())
    screen = ScreenRect(primary.x, primary.y, primary.width, primary.height)
    mouse = VirtualMouse(screen) if os.environ.get('REHAND_NO_INPUT') == '1' else MouseController()
    service = ApplicationService(screen, mouse, visible_contact=visible_contact)
    window = MainWindow(service)
    if visible_contact:
        window.setWindowTitle('reHand · Видимое касание (пробный режим)')
    window.show()
    available = application.primaryScreen().availableGeometry()
    window.resize(min(1180, available.width()), min(820, available.height()))
    application.aboutToQuit.connect(service.close)
    service.start()
    smoke_ms = os.environ.get('REHAND_UI_SMOKE_MS')
    if smoke_ms:
        QTimer.singleShot(int(smoke_ms), window.close)
    try:
        return application.exec()
    finally:
        service.close()
        service.wait_closed()
