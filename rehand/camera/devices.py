from __future__ import annotations

from collections.abc import Iterable

import cv2

from .models import CameraDevice


def _device_id(
    path: str,
    backend: int,
    index: int,
    name: str = "",
    vid: int | None = None,
    pid: int | None = None,
) -> str:
    if vid is not None and pid is not None:
        return f"usb:{int(vid):04x}:{int(pid):04x}:{name.strip().lower()}"
    normalized = (path or "").strip().lower()
    return normalized or f"opencv:{backend}:{index}"


def _enumerate_with_provider(backend: int) -> list[CameraDevice]:
    try:
        from cv2_enumerate_cameras import enumerate_cameras
    except ImportError:
        return []

    devices: list[CameraDevice] = []
    try:
        camera_infos: Iterable = enumerate_cameras(backend)
        for info in camera_infos:
            path = str(getattr(info, "path", "") or "")
            index = int(info.index)
            actual_backend = int(getattr(info, "backend", backend))
            name = str(getattr(info, "name", "") or f"Камера {index + 1}")
            devices.append(
                CameraDevice(
                    id=_device_id(
                        path,
                        actual_backend,
                        index,
                        name,
                        getattr(info, "vid", None),
                        getattr(info, "pid", None),
                    ),
                    index=index,
                    backend=actual_backend,
                    name=name,
                    path=path,
                )
            )
    except Exception:
        return []
    return devices


def _probe_opencv(max_devices: int = 6) -> list[CameraDevice]:
    devices: list[CameraDevice] = []
    backend = cv2.CAP_MSMF
    for index in range(max(1, max_devices)):
        capture = cv2.VideoCapture(index, backend)
        try:
            if not capture.isOpened():
                continue
            devices.append(
                CameraDevice(
                    id=_device_id("", backend, index),
                    index=index,
                    backend=backend,
                    name=f"Камера {index + 1}",
                )
            )
        finally:
            capture.release()
    return devices


def enumerate_camera_devices(max_fallback_devices: int = 6) -> tuple[CameraDevice, ...]:
    # Media Foundation usually gives the highest real capture rate. DirectShow
    # is also enumerated because virtual phone/OBS cameras may exist only there.
    # Stable IDs merge duplicate views of the same physical USB device.
    devices = _enumerate_with_provider(cv2.CAP_MSMF)
    devices.extend(_enumerate_with_provider(cv2.CAP_DSHOW))
    if not devices:
        devices = _probe_opencv(max_fallback_devices)

    unique: list[CameraDevice] = []
    seen: set[str] = set()
    for device in devices:
        if device.id in seen:
            continue
        seen.add(device.id)
        unique.append(device)
    return tuple(unique)


def find_saved_device(
    devices: tuple[CameraDevice, ...],
    device_id: str,
    fallback_index: int,
) -> CameraDevice | None:
    if device_id:
        for device in devices:
            if device.id == device_id:
                return device
    for device in devices:
        if device.index == fallback_index:
            return device
    return devices[0] if devices else None
