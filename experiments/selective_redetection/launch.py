"""Separate executable entry point; permanently virtual, never records video."""
import sys

from PySide6.QtCore import QTimer
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QApplication
from screeninfo import get_monitors

from rehand.hand.cursor import ScreenRect
from experiments.selective_redetection.live_service import LiveService
from experiments.selective_redetection.live_ui import LiveTestDialog


def screen_for_monitors(monitors):
    primary = next((item for item in monitors if getattr(item,'is_primary',False)),monitors[0])
    return ScreenRect(primary.x,primary.y,primary.width,primary.height)


def main():
    application = QApplication.instance() or QApplication(sys.argv)
    application.setApplicationName('reHand Live Test')
    application.setFont(QFont('Segoe UI',10))
    if '--verify-model' in sys.argv:
        from experiments.selective_redetection.smoke import verify_model
        verify_model()
        return 0
    # Match the production app's physical cursor coordinates. Qt window
    # geometry is logical on scaled displays and is used only for window size.
    bounds = screen_for_monitors(get_monitors())
    if '--smoke' in sys.argv:
        from experiments.selective_redetection.smoke import make_service,check_window
        service = make_service(bounds)
    else:
        service = LiveService(bounds)
    window = LiveTestDialog(service)
    available = application.primaryScreen().availableGeometry()
    window.resize(min(980,available.width()),min(780,available.height()))
    application.aboutToQuit.connect(service.close)
    window.show()
    service.start()
    if '--smoke' in sys.argv:
        QTimer.singleShot(500,lambda:check_window(application,window))
    try:
        return application.exec()
    finally:
        service.close()
        if not service.wait_closed(5):
            raise RuntimeError('Живая проверка не завершила рабочие потоки')


if __name__ == '__main__':
    sys.exit(main())
