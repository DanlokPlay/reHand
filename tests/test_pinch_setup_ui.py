from PySide6.QtCore import Qt, QTimer
from PySide6.QtTest import QTest

from rehand.hand.pinch_calibration import CalibrationStatus
from rehand.ui.main_window import MainWindow
from rehand.ui.pinch_setup import PinchSetupDialog
from .test_native_ui import qt, preview_service
from .test_application import build, wait_for


def test_capture_validation_and_explicit_save_are_distinct_steps(qt,tmp_path):
    service=preview_service(tmp_path)
    status=[CalibrationStatus(hand_visible=True)]
    captured,finished=[],[]
    service.pinch_setup_status=lambda:status[0]
    service.capture_pinch_example=lambda:captured.append(True)
    service.end_pinch_setup=lambda **kwargs:finished.append(kwargs)
    dialog=PinchSetupDialog(service)
    try:
        dialog.show()
        qt.processEvents()
        assert dialog.capture_button.isVisible() and not dialog.save_button.isVisible()
        QTest.keyClick(dialog,Qt.Key_Space)
        assert captured==[True]
        status[0]=CalibrationStatus(recording=True,hand_visible=True,progress=.5,samples=40)
        dialog.present()
        QTest.keyClick(dialog,Qt.Key_Space)
        assert captured==[True] and not dialog.capture_button.isEnabled()
        status[0]=CalibrationStatus(step=4,message='Повторите запись')
        dialog.present()
        assert dialog.retry_button.isVisible() and not dialog.save_button.isEnabled()
        dialog.save()
        assert not finished
        status[0]=CalibrationStatus(step=4,can_apply=True)
        dialog.present()
        QTest.mouseClick(dialog.save_button,Qt.LeftButton)
        assert finished==[{'apply':True}]
    finally:
        dialog.close()
        service.close()


def test_parent_closing_during_modal_setup_cancels_and_releases_session(qt,tmp_path):
    service,mouse=build(tmp_path)
    service.experimental_pinch = True
    service.start()
    wait_for(lambda:service.latest().ready)
    window=MainWindow(service,register_hotkey=False)
    window.show()
    QTimer.singleShot(20,window.close)
    window.show_pinch_setup()
    QTest.qWait(60)
    qt.processEvents()
    assert service.closed and service.calibration is None
    assert not service._configuration_depth and not mouse.left_pressed
    assert service.wait_closed(1)
