import sys

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from screeninfo import get_monitors

from experiments.selective_redetection.launch import screen_for_monitors
from experiments.dual_camera_probe.service import CameraPair, RoleService
from experiments.dual_camera_probe.ui import DualCameraDialog


def main():
    application = QApplication.instance() or QApplication(sys.argv)
    application.setApplicationName('reHand Two Camera Test')
    if '--verify-model' in sys.argv:
        from experiments.dual_camera_probe.smoke import verify_models
        verify_models()
        return 0
    bounds = screen_for_monitors(get_monitors())
    if '--smoke' in sys.argv:
        from experiments.dual_camera_probe.smoke import make_pair, check_window
        pair = make_pair(bounds)
    else:
        pair = CameraPair(RoleService(bounds,'camera'),RoleService(bounds,'scrcpy'))
    window = DualCameraDialog(pair)
    available = application.primaryScreen().availableGeometry()
    window.resize(min(1180,available.width()),min(800,available.height()))
    application.aboutToQuit.connect(pair.close)
    window.show()
    pair.start()
    if '--smoke' in sys.argv:
        QTimer.singleShot(700,lambda:check_window(application,window))
    try:
        return application.exec()
    finally:
        pair.close()
        if not pair.wait_closed(5):raise RuntimeError('Не завершились оба источника/распознавателя')


if __name__ == '__main__':sys.exit(main())
