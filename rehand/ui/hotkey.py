import ctypes
from ctypes import wintypes

from PySide6.QtCore import QAbstractNativeEventFilter


class PauseHotkey(QAbstractNativeEventFilter):
    ID = 0x5248

    def __init__(self, application, callback):
        super().__init__()
        self.application, self.callback = application, callback
        self.registered = bool(ctypes.windll.user32.RegisterHotKey(None,self.ID,0x4000|0x0002|0x0001,0x20))
        if self.registered:
            application.installNativeEventFilter(self)

    def nativeEventFilter(self, event_type, message):
        if event_type in (b'windows_generic_MSG', b'windows_dispatcher_MSG'):
            msg = wintypes.MSG.from_address(int(message))
            if msg.message==0x0312 and msg.wParam==self.ID:
                self.callback()
                return True,0
        return False,0

    def close(self):
        if self.registered:
            ctypes.windll.user32.UnregisterHotKey(None,self.ID)
            self.application.removeNativeEventFilter(self)
            self.registered=False
