"""Declared camera modes and conservative startup validation."""
from dataclasses import dataclass
import re

import numpy as np


@dataclass(frozen=True)
class CameraCapabilities:
    camera_id: str
    sizes: tuple
    fps: tuple
    high_speed: tuple


@dataclass(frozen=True)
class PhoneMode:
    size: tuple | None
    capture_fps: int
    output_fps: int
    high_speed: bool = False
    encoder: str | None = None


def camera_capabilities(output, facing):
    groups, current, high_speed = [], None, False
    for line in output.splitlines():
        match = re.search(r'--camera-id=([^\s]+).*?\((front|back|external)\b', line)
        rates = re.search(r'fps=\{([^}]+)\}', line)
        fps = tuple(sorted({int(n) for n in re.findall(r'\d+', rates[1])})) if rates else ()
        if match:
            current = dict(camera_id=match[1], facing=match[2], sizes=set(), fps=fps, high_speed=[])
            groups.append(current)
            high_speed = False
        elif current is not None and re.search(r'\bhigh[- ]speed\b', line, re.I):
            high_speed = True
        elif current is not None:
            for w, h in re.findall(r'(?<!\d)(\d{2,5})\s*[x×]\s*(\d{2,5})(?!\d)', line):
                size = int(w), int(h)
                if all(16 <= n <= 16384 for n in size):
                    if high_speed:
                        current['high_speed'].append((size, fps))
                    else:
                        current['sizes'].add(size)
    selected = next((g for g in groups if g['facing'] == facing), None)
    if not selected or not re.fullmatch(r'[A-Za-z0-9_./:\-]{1,80}', selected['camera_id']):
        return None
    sizes = tuple(sorted(selected['sizes'], key=lambda s: (s[0]*s[1], s), reverse=True))
    return CameraCapabilities(selected['camera_id'], sizes, selected['fps'], tuple(selected['high_speed']))


def phone_modes(caps, requested_fps=0, resolution=None):
    """Use the camera's high-speed session when regular 60 is unavailable."""
    sizes = (resolution,) if resolution else caps.sizes or (None,)
    safe = tuple(s for s in sizes if s and max(s) <= 1920 and min(s) <= 1088)
    # After a broken full-resolution stream, skip the long ladder of sensor
    # sizes and try a few useful video sizes directly.
    regular = (resolution,) if resolution else tuple(dict.fromkeys((sizes[0], *safe[:2],
                                  *(((1280, 720),) if (1280, 720) in sizes else ()))))
    result = []
    if requested_fps != 30:
        if not caps.fps or 60 in caps.fps:
            result.extend(PhoneMode(s, 60, 60) for s in regular)
        for size, rates in sorted(caps.high_speed, key=lambda p: (max(p[0]) > 1280, -p[0][0]*p[0][1])):
            if resolution and size != resolution:
                continue
            candidates = [fps for fps in rates if fps >= 60]
            if candidates and max(size) <= 1920:
                result.append(PhoneMode(size, min(candidates), 60, True))
        if requested_fps == 60 and not result:
            result.extend(PhoneMode(s, 60, 60) for s in (safe[:2] or sizes[:1]))
    result.extend(PhoneMode(s, 30, 30) for s in regular)
    return tuple(dict.fromkeys(result))


def broken_green_frame(image):
    """Identify the almost empty YUV-green output, not general green scenes."""
    sample = image[::max(1, image.shape[0]//90), ::max(1, image.shape[1]//120)].astype(np.float32)
    b, g, r = (sample[:, :, i] for i in range(3))
    return (float(b.mean()) < 3 and float(r.mean()) < 3 and 35 < float(g.mean()) < 155
            and float(b.std()) < 3 and float(r.std()) < 3 and float(g.std()) < 12
            and float(((g > b+35) & (g > r+35)).mean()) > .96)
