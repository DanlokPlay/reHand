"""Keep foreground input timing when Windows occludes the controller window."""
import ctypes
from ctypes import wintypes
import os


class PowerState(ctypes.Structure):
    _fields_ = [('Version', wintypes.ULONG), ('ControlMask', wintypes.ULONG), ('StateMask', wintypes.ULONG)]


class InputTiming:
    MASK = 1 | 4  # EXECUTION_SPEED and IGNORE_TIMER_RESOLUTION

    def __init__(self, *, prioritize=False):
        self.active = False
        self._saved = None
        self._period = False
        self._prioritize = prioritize
        self._priority = None
        self.priority_applied = False

    def set_active(self, active):
        active = bool(active)
        if active == self.active:
            return
        if not active:
            self.close()
            return
        self.active = True
        if os.name != 'nt':
            return
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        signature = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        kernel.GetProcessInformation.argtypes = signature
        kernel.SetProcessInformation.argtypes = signature
        handle = kernel.GetCurrentProcess()
        if self._prioritize:
            try:
                kernel.GetPriorityClass.argtypes = [wintypes.HANDLE]
                kernel.GetPriorityClass.restype = wintypes.DWORD
                kernel.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
                kernel.SetPriorityClass.restype = wintypes.BOOL
                previous = kernel.GetPriorityClass(handle)
                if previous in (0x8000, 0x80, 0x100):
                    self.priority_applied = True
                elif previous and kernel.SetPriorityClass(handle, 0x8000):
                    self._priority = kernel, handle, previous
                    self.priority_applied = True
            except (AttributeError, OSError):
                pass
        try:
            state = PowerState(1, 0, 0)
            if kernel.GetProcessInformation(handle, 4, ctypes.byref(state), ctypes.sizeof(state)):
                self._saved = kernel, handle, PowerState(state.Version, state.ControlMask, state.StateMask)
                requested = PowerState(1, state.ControlMask | self.MASK, state.StateMask & ~self.MASK)
                if not kernel.SetProcessInformation(handle, 4, ctypes.byref(requested), ctypes.sizeof(requested)):
                    self._saved = None
        except (AttributeError, OSError):
            self._saved = None
        self._period = ctypes.WinDLL('winmm').timeBeginPeriod(1) == 0

    def close(self):
        if self._period:
            ctypes.WinDLL('winmm').timeEndPeriod(1)
            self._period = False
        if self._saved is not None:
            kernel, handle, saved = self._saved
            kernel.SetProcessInformation(handle, 4, ctypes.byref(saved), ctypes.sizeof(saved))
            self._saved = None
        if self._priority is not None:
            kernel, handle, previous = self._priority
            kernel.SetPriorityClass(handle, previous)
            self._priority = None
        self.priority_applied = False
        self.active = False
