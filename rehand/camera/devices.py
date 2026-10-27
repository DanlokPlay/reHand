from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
import hashlib

import cv2

from .models import CameraDevice, CameraSource


_VIRTUAL_CAMERA_MARKERS = (
    "droidcam",
    "obs virtual",
    "virtual camera",
    "manycam",
    "snap camera",
    "ndi video",
)


def _normalized_name(name: str) -> str:
    return " ".join((name or "").strip().lower().split())


def _virtual_device_id(path: str, name: str) -> str:
    normalized_path = (path or "").strip().lower()
    if "\\root#media#" in normalized_path:
        # Media Foundation and DirectShow append different category GUIDs to
        # the same virtual-device path. The prefix identifies the device.
        return f"virtual:{normalized_path.split('#{', 1)[0]}"
    return f"virtual:{_normalized_name(name)}"


def _looks_virtual(path: str, name: str) -> bool:
    normalized_path = (path or "").strip().lower()
    normalized_name = _normalized_name(name)
    return "\\root#media#" in normalized_path or any(
        marker in normalized_name for marker in _VIRTUAL_CAMERA_MARKERS
    )


def _device_id(
    path: str,
    backend: int,
    index: int,
    name: str = "",
    vid: int | None = None,
    pid: int | None = None,
) -> str:
    if _looks_virtual(path, name):
        return _virtual_device_id(path, name)
    if vid is not None and pid is not None:
        legacy = f"usb:{int(vid):04x}:{int(pid):04x}:{name.strip().lower()}"
        normalized = (path or '').strip().lower()
        if 'usb#' in normalized:
            # The instance distinguishes two identical cameras; backend-specific
            # category GUIDs after it do not identify a different device.
            instance = normalized.split('#{', 1)[0]
            suffix = hashlib.sha256(instance.encode('utf-8')).hexdigest()[:16]
            return f'{legacy}@{suffix}'
        return legacy
    normalized = (path or "").strip().lower()
    return normalized.split('#{', 1)[0] or f"opencv:{backend}:{index}"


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
            source = CameraSource(index=index, backend=actual_backend, path=path)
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
                    sources=(source,),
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
                    sources=(CameraSource(index=index, backend=backend),),
                )
            )
        finally:
            capture.release()
    return devices


def _merge_camera_devices(devices: Iterable[CameraDevice]) -> tuple[CameraDevice, ...]:
    unique: list[CameraDevice] = []
    positions: dict[str, int] = {}
    for device in devices:
        if device.id in positions:
            position = positions[device.id]
            existing = unique[position]
            sources = list(existing.available_sources)
            known = {(source.backend, source.index) for source in sources}
            for source in device.available_sources:
                key = (source.backend, source.index)
                if key not in known:
                    sources.append(source)
                    known.add(key)
            unique[position] = replace(existing, sources=tuple(sources))
            continue
        positions[device.id] = len(unique)
        unique.append(device)
    return tuple(unique)


def enumerate_camera_devices(max_fallback_devices: int = 6) -> tuple[CameraDevice, ...]:
    # Media Foundation usually gives the highest real capture rate. DirectShow
    # is also enumerated because virtual phone/OBS cameras may exist only there.
    # Stable IDs merge duplicate views of the same physical USB device.
    devices = _enumerate_with_provider(cv2.CAP_MSMF)
    devices.extend(_enumerate_with_provider(cv2.CAP_DSHOW))
    if not devices:
        devices = _probe_opencv(max_fallback_devices)
    return _merge_camera_devices(devices)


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
