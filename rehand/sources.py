from __future__ import annotations

import threading
from .camera.scrcpy import query_phone_capabilities
from .camera.android import device_states, find_adb_executable
from .camera.history import ModeHistory, ModeRecord, phone_key
from .camera.selection import resolve_camera_device
import time

from .camera import (CameraService, CameraFormat, ScrcpyCameraService, enumerate_camera_devices,
                     load_saved_camera_profile, ordered_camera_devices, resolution_order_for_device,
                     verified_resolution_options)


class SourceManager:
    def __init__(self, history=None):
        self.lock = threading.RLock()
        self.devices = ()
        self.verified = {}
        self._phone_caps = {}
        self._phone_serial = None
        self._phone_requests = {}
        self._last_camera_id = ''
        self.history = history or ModeHistory()

    def phone_devices(self):
        adb = find_adb_executable()
        return device_states(adb) if adb else ()

    def phone_capabilities(self, facing):
        with self.lock:
            return self._phone_caps.get(facing)

    def mode_records(self, settings):
        if settings.source == 'scrcpy':
            key = phone_key(self._phone_serial, settings.facing) if self._phone_serial else ''
        else:
            key = settings.camera_id or self._last_camera_id
        records = self.history.records(key)
        if settings.source == 'camera' and not records:
            device = resolve_camera_device(self.devices, key)
            if device is not None and resolve_camera_device(self.devices, device.legacy_id) is device:
                records = self.history.records(device.legacy_id)
        return records

    def record_failure(self, source, settings, status):
        if settings.source == 'camera' and settings.resolution:
            self.history.remember(status.device_id or settings.camera_id, ModeRecord(
                *settings.resolution, 30, 0, False, status.error or 'Режим не запустился', updated=time.time()))

    def phone_sizes(self, facing):
        with self.lock:
            caps = self._phone_caps.get(facing)
            return tuple(dict.fromkeys((*caps.sizes, *(size for size, _ in caps.high_speed)))) if caps else ()

    def record_phone(self, source):
        facing, serial, caps = source.phone_info
        if caps is not None:
            self._record_phone(facing, serial, caps)

    def _record_phone(self, facing, serial, caps):
        with self.lock:
            if self._phone_serial != serial:
                self._phone_caps.clear()
            self._phone_serial = serial
            self._phone_caps[facing] = caps

    def refresh_phone(self, facing, cancel):
        token = object()
        with self.lock:
            self._phone_requests[facing] = token
        serial, caps = query_phone_capabilities(facing, cancel)
        with self.lock:
            if not cancel.is_set() and self._phone_requests.get(facing) is token:
                self._record_phone(facing, serial, caps)

    def refresh(self):
        devices = tuple(enumerate_camera_devices())
        with self.lock:
            self.devices = devices
        return devices

    def formats(self, device_id):
        with self.lock:
            device_id = device_id or self._last_camera_id
            remembered = tuple(CameraFormat(r.width, r.height, r.measured) for r in self.history.records(device_id) if r.success)
            return verified_resolution_options((*self.verified.get(device_id, ()), *remembered))

    def record(self, status):
        if status.ready and status.width and status.height:
            if not status.device_id.startswith('scrcpy:'):
                self.history.record_status(status)
                self._last_camera_id = status.device_id
            with self.lock:
                formats = self.verified.get(status.device_id, ())
                self.verified[status.device_id] = verified_resolution_options(
                    (*formats, CameraFormat(status.width, status.height, status.fps)))

    def candidates(self, settings):
        if settings.source == 'scrcpy':
            return (ScrcpyCameraService(camera_facing=settings.facing, phone_fps=settings.phone_fps,
                                        resolution=settings.phone_resolution, zoom=settings.phone_zoom, history=self.history),)
        devices = self.devices or self.refresh()
        profile = load_saved_camera_profile()
        ordered = ordered_camera_devices(devices, profile, settings.camera_id)
        if settings.camera_id:
            selected = resolve_camera_device(devices, settings.camera_id)
            if selected is None:
                raise RuntimeError('Выбранная камера недоступна. Выберите другую в настройках.')
            ordered = (selected,)
        if not ordered:
            raise RuntimeError('Камеры не найдены. Подключите камеру или телефон.')
        return tuple(CameraService(device_index=d.index, device_id=d.id, device_name=d.name,
                                   preferred_backend=d.backend, device_sources=d.available_sources,
                                   is_virtual=d.is_virtual,
                                   camera_mode=settings.camera_mode,
                                   candidate_modes=(settings.resolution,) if settings.resolution else resolution_order_for_device(d, profile),
                                   strict_resolution=settings.resolution is not None,
                                   use_saved_profile=settings.resolution is None) for d in ordered)
