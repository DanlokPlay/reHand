from __future__ import annotations

import json
from pathlib import Path

from ..config import CAMERA_CANDIDATE_MODES, CAMERA_PROFILE_PATH, CAMERA_TARGET_FPS
from .models import CameraDevice, CameraFormat, CameraProfile


DEFAULT_CAMERA_RESOLUTION = (1280, 720)


def resolve_camera_device(devices, device_id):
    """Migrate an old identifier only when it names one unambiguous device."""
    if not device_id:
        return None
    exact = next((item for item in devices if item.id == device_id), None)
    if exact is not None:
        return exact
    matches = [item for item in devices if item.legacy_id == device_id
               or item.id == device_id.lower().split('#{', 1)[0]]
    return matches[0] if len(matches) == 1 else None


def load_saved_camera_profile(
    path: str | Path = CAMERA_PROFILE_PATH,
) -> CameraProfile | None:
    try:
        values = json.loads(Path(path).read_text(encoding="utf-8"))
        return CameraProfile(**values)
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None


def ordered_camera_devices(
    devices: tuple[CameraDevice, ...] | list[CameraDevice],
    profile: CameraProfile | None = None,
    preferred_id: str = "",
) -> tuple[CameraDevice, ...]:
    """Respect explicit choices; prefer physical webcams in automatic mode."""
    devices = tuple(devices)
    priority = [preferred_id, profile.device_id if profile else ""]
    ordered: list[CameraDevice] = []
    used: set[str] = set()
    for device_id in priority:
        if not device_id:
            continue
        device = resolve_camera_device(devices, device_id)
        if device_id != preferred_id and device is not None and device.is_virtual and any(not item.is_virtual for item in devices):
            continue
        if device is not None and device.id not in used:
            ordered.append(device)
            used.add(device.id)
    for device in sorted(devices, key=lambda item: item.is_virtual):
        if device.id not in used:
            ordered.append(device)
            used.add(device.id)
    return tuple(ordered)


def resolution_options(
    device: CameraDevice | None,
    candidates: tuple[tuple[int, int], ...] = CAMERA_CANDIDATE_MODES,
) -> tuple[CameraFormat, ...]:
    """Return deduplicated selectable resolutions, with 720p first."""
    declared = tuple(device.formats) if device is not None else ()
    values: list[CameraFormat] = []
    seen: set[tuple[int, int]] = set()

    def append(width: int, height: int, fps: float = CAMERA_TARGET_FPS) -> None:
        key = (int(width), int(height))
        if key in seen or key[0] <= 0 or key[1] <= 0:
            return
        seen.add(key)
        values.append(CameraFormat(key[0], key[1], fps))

    append(*DEFAULT_CAMERA_RESOLUTION)
    for item in declared:
        append(item.width, item.height, item.fps or CAMERA_TARGET_FPS)
    for width, height in candidates:
        append(width, height)
    return tuple(values)


def verified_resolution_options(
    formats: tuple[CameraFormat, ...] | list[CameraFormat],
) -> tuple[CameraFormat, ...]:
    """Only tested modes are selectable; sort them by increasing image size."""
    unique: dict[tuple[int, int], CameraFormat] = {}
    for item in formats:
        if item.width > 0 and item.height > 0:
            key = (item.width, item.height)
            if key not in unique or item.fps > unique[key].fps:
                unique[key] = item
    return tuple(sorted(unique.values(), key=lambda item: (item.pixels, item.width, item.height)))


def resolution_order_for_device(
    device: CameraDevice,
    profile: CameraProfile | None,
) -> tuple[tuple[int, int], ...]:
    """Saved resolution, 720p default, then remaining selectable modes."""
    values: list[tuple[int, int]] = []
    if profile is not None and profile.device_id == device.id:
        values.append((profile.width, profile.height))
    for item in resolution_options(device):
        value = (item.width, item.height)
        if value not in values:
            values.append(value)
    return tuple(values)
