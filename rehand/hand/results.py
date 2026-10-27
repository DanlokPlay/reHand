from __future__ import annotations

from dataclasses import dataclass

from .controller import MouseCommand
from .session import SessionUpdate


@dataclass(frozen=True)
class PipelineMetrics:
    camera_fps: float = 0.0
    source_fps: float = 0.0
    cursor_fps: float = 0.0
    landmark_fps: float = 0.0
    frame_age_ms: float = 0.0
    latency_ms: float = 0.0


@dataclass(frozen=True)
class HandPipelineOutput:
    cursor_position: tuple[int, int] | None
    commands: tuple[MouseCommand, ...]
    landmarks: object | None
    session: SessionUpdate
    metrics: PipelineMetrics
    flow_quality: float = 0.0
    observation_timestamp: float | None = None
    generation: int = 0
    enabled: bool = True
    gesture_timestamp: float | None = None
    motion_timestamp: float | None = None

