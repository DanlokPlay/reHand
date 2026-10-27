from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class CameraFormat:
    width: int
    height: int
    fps: float
    fourcc: str = "MJPG"

    @property
    def pixels(self) -> int:
        return max(0, self.width) * max(0, self.height)

    @property
    def label(self) -> str:
        fps = int(round(self.fps)) if self.fps > 0 else 0
        return f"{self.width}×{self.height} · {fps} FPS"


@dataclass(frozen=True)
class CameraSource:
    index: int
    backend: int
    path: str = ""


@dataclass(frozen=True)
class CameraDevice:
    id: str
    index: int
    backend: int
    name: str
    path: str = ""
    formats: tuple[CameraFormat, ...] = field(default_factory=tuple)
    sources: tuple[CameraSource, ...] = field(default_factory=tuple)

    @property
    def is_virtual(self) -> bool:
        return self.id.startswith("virtual:")

    @property
    def legacy_id(self) -> str:
        return self.id.rsplit('@', 1)[0] if self.id.startswith('usb:') else self.id

    @property
    def available_sources(self) -> tuple[CameraSource, ...]:
        if self.sources:
            return self.sources
        return (CameraSource(self.index, self.backend, self.path),)


@dataclass(frozen=True)
class CapturedFrame:
    sequence: int
    timestamp: float
    image: Any
    source_size: tuple[int, int] | None = None

    @property
    def width(self) -> int:
        return int(self.image.shape[1])

    @property
    def height(self) -> int:
        return int(self.image.shape[0])


@dataclass(frozen=True)
class CameraProfile:
    device_index: int
    backend: int
    fourcc: str
    width: int
    height: int
    requested_fps: int
    measured_fps: float
    device_id: str = ""
    device_name: str = ""
    read_success_ratio: float = 1.0
    frame_age_p95_ms: float = 0.0


@dataclass(frozen=True)
class CameraCandidate:
    backend: int
    fourcc: str
    width: int
    height: int
    requested_fps: int
    measured_fps: float
    device_index: int = 0
    device_id: str = ""
    device_name: str = ""
    read_success_ratio: float = 1.0
    frame_age_p95_ms: float = 0.0

    @property
    def pixels(self) -> int:
        return max(0, self.width) * max(0, self.height)

    @property
    def frame_interval_ms(self) -> float:
        return 1000.0 / self.measured_fps if self.measured_fps > 0 else float("inf")

    @property
    def stable(self) -> bool:
        advertised = max(1.0, float(self.requested_fps))
        required_fps = 55.0 if advertised >= 55.0 else advertised * 0.80
        age_limit = self.frame_interval_ms * 2.0
        return (
            self.width >= 640
            and self.height >= 480
            and self.read_success_ratio >= 0.97
            and self.measured_fps >= required_fps
            and self.frame_age_p95_ms <= age_limit
        )
