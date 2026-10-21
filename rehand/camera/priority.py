"""Scoped access to the Windows camera auto-exposure-priority property."""
from __future__ import annotations

import ctypes
import sys
import uuid


class GUID(ctypes.Structure):
    _fields_ = [('bytes', ctypes.c_ubyte * 16)]

    def __init__(self, value):
        super().__init__()
        self.bytes[:] = uuid.UUID(value).bytes_le


class _PropertyFields(ctypes.Structure):
    _fields_ = [('set', GUID), ('id', ctypes.c_uint32), ('flags', ctypes.c_uint32)]


class _Property(ctypes.Union):
    _anonymous_ = ('fields',)
    _fields_ = [('fields', _PropertyFields), ('alignment', ctypes.c_uint64)]


class CameraProperty(ctypes.Structure):
    _fields_ = [('property', _Property), ('value', ctypes.c_int32),
                ('flags', ctypes.c_uint32), ('capabilities', ctypes.c_uint32)]


def _check(status):
    if status < 0:
        raise OSError(f'Camera control HRESULT 0x{status & 0xffffffff:08X}')


def _method(pointer, index, result, *arguments):
    table = ctypes.cast(pointer, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    return ctypes.WINFUNCTYPE(result, ctypes.c_void_p, *arguments)(table[index])


class WindowsCameraControl:
    """Own and dispose one temporary MF/COM control on the calling thread."""

    def __init__(self, path):
        if sys.platform != 'win32':
            raise OSError('Windows camera controls unavailable')
        self.attributes = ctypes.c_void_p()
        self.source = ctypes.c_void_p()
        self.control = ctypes.c_void_p()
        self.com_owned = self.mf_owned = False
        self.ole = ctypes.WinDLL('ole32')
        self.mfplat = ctypes.WinDLL('mfplat')
        self.mf = ctypes.WinDLL('mf')
        self.ole.CoInitializeEx.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        self.ole.CoInitializeEx.restype = ctypes.c_int32
        self.mfplat.MFStartup.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
        self.mfplat.MFStartup.restype = ctypes.c_int32
        self.mfplat.MFCreateAttributes.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint32]
        self.mfplat.MFCreateAttributes.restype = ctypes.c_int32
        self.mf.MFCreateDeviceSource.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        self.mf.MFCreateDeviceSource.restype = ctypes.c_int32
        try:
            status = self.ole.CoInitializeEx(None, 0)
            # An existing STA is also usable; do not uninitialize its owner.
            if status != -2147417850:  # RPC_E_CHANGED_MODE
                _check(status)
                self.com_owned = True
            _check(self.mfplat.MFStartup(0x20070, 0))
            self.mf_owned = True
            _check(self.mfplat.MFCreateAttributes(ctypes.byref(self.attributes), 2))
            source_type = GUID('C60AC5FE-252A-478F-A0EF-BC8FA5F7CAD3')
            video_type = GUID('8AC3587A-4AE7-42D8-99E0-0A6013EEF90F')
            link = GUID('58F0AAD8-22BF-4F8A-BB3D-D2C4978C6E2F')
            _check(_method(self.attributes, 24, ctypes.c_int32, ctypes.POINTER(GUID), ctypes.POINTER(GUID))(
                self.attributes, ctypes.byref(source_type), ctypes.byref(video_type)))
            _check(_method(self.attributes, 25, ctypes.c_int32, ctypes.POINTER(GUID), ctypes.c_wchar_p)(
                self.attributes, ctypes.byref(link), path))
            _check(self.mf.MFCreateDeviceSource(self.attributes, ctypes.byref(self.source)))
            iid = GUID('28F54685-06FD-11D2-B27A-00A0C9223196')
            _check(_method(self.source, 0, ctypes.c_int32, ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p))(
                self.source, ctypes.byref(iid), ctypes.byref(self.control)))
        except BaseException:
            self.close()
            raise

    def _request(self, value=None):
        request = CameraProperty()
        request.property.set = GUID('C6E13370-30AC-11D0-A18C-00A0C9118956')
        request.property.id = 19
        request.property.flags = 1 if value is None else 2
        request.value = 0 if value is None else value
        request.flags = 2  # KSPROPERTY_CAMERACONTROL_FLAGS_MANUAL
        response = CameraProperty()
        returned = ctypes.c_uint32()
        data = response if value is None else request
        _check(_method(self.control, 3, ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint32,
                       ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32))(
            self.control, ctypes.byref(request), ctypes.sizeof(request), ctypes.byref(data),
            ctypes.sizeof(data), ctypes.byref(returned)))
        if value is None:
            if returned.value < 28 or response.value not in (0, 1):
                raise OSError('Invalid camera priority response')
            return response.value

    def read(self):
        return self._request()

    def write(self, value):
        if value not in (0, 1):
            raise ValueError('Invalid camera priority')
        self._request(value)

    def close(self):
        if self.control.value:
            _method(self.control, 2, ctypes.c_uint32)(self.control)
            self.control = ctypes.c_void_p()
        if self.source.value:
            _method(self.source, 12, ctypes.c_int32)(self.source)
            _method(self.source, 2, ctypes.c_uint32)(self.source)
            self.source = ctypes.c_void_p()
        if self.attributes.value:
            _method(self.attributes, 2, ctypes.c_uint32)(self.attributes)
            self.attributes = ctypes.c_void_p()
        if self.mf_owned:
            self.mfplat.MFShutdown()
            self.mf_owned = False
        if self.com_owned:
            self.ole.CoUninitialize()
            self.com_owned = False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class CameraPriorityLease:
    def __init__(self, path, *, control_factory=WindowsCameraControl):
        self.path = path
        self.factory = control_factory
        self.changed = False
        self.closed = False
        with self.factory(path) as control:
            self.original = control.read()
            if self.original not in (0, 1):
                raise OSError('Invalid initial camera priority')
            if self.original == 1:
                try:
                    control.write(0)
                    if control.read() != 0:
                        raise OSError('Camera priority change not confirmed')
                except BaseException:
                    control.write(self.original)
                    raise
                self.changed = True

    def close(self):
        if self.closed:
            return
        if self.changed:
            with self.factory(self.path) as control:
                # Respect changes made by another application since acquisition.
                if control.read() == 0:
                    control.write(self.original)
                    if control.read() != self.original:
                        raise OSError('Camera priority restore not confirmed')
        self.closed = True
