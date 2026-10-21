"""Own the single Qt application for the entire test process."""
import os

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest


@pytest.fixture(scope='session', autouse=True)
def qt_application_owner():
    # Several modules expose their own qt fixture. A module fixture may be
    # released while Qt still has deferred events from its widgets. Keep the
    # QApplication alive across all of them rather than destroy/recreate it.
    from PySide6.QtWidgets import QApplication
    application = QApplication.instance() or QApplication([])
    yield application


@pytest.fixture(autouse=True)
def dispose_test_windows(qt_application_owner):
    yield
    from PySide6.QtCore import QCoreApplication, QEvent
    # Closing a top-level widget hides it, but Python signal cycles can keep
    # it alive into the next test. Finish Qt's deferred destruction while
    # the wrappers are still strongly owned here, as a GUI test harness does.
    windows = list(qt_application_owner.topLevelWidgets())
    for window in windows:
        window.close()
        window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    qt_application_owner.processEvents()
