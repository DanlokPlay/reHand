from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class AppMode(str, Enum):
    HAND = "hand"
    HEATMAP = "heatmap"
    CURSOR = "cursor"


class StartupStage(str, Enum):
    STARTING = "Запуск приложения"
    CAMERA = "Подключаем камеру"
    FIRST_FRAME = "Получаем первый кадр"
    RESOLUTION = "Проверяем частоту и задержку"
    MODELS = "Запускаем распознавание руки"
    READY = "Готово"
    ERROR = "Ошибка запуска"


@dataclass
class CameraStatus:
    stage: StartupStage = StartupStage.STARTING
    ready: bool = False
    error: Optional[str] = None
    width: int = 0
    height: int = 0
    fps: float = 0.0
    used_cached_profile: bool = False
    device_id: str = ""
    device_name: str = ""
    backend: int = 0
    warning: Optional[str] = None
    last_frame_sequence: int = 0
    last_frame_at: float = 0.0


@dataclass
class HandControlState:
    enabled: bool = True
    mouse_pressed: bool = False
    current_gesture: str = "Поднимите руку"
    gesture_detail: str = "Рука не обнаружена"
    gesture_color: tuple[int, int, int] = (212, 212, 212)
    v_progress: float = 0.0
    hand_confidence: float = 0.0
    hand_visible: bool = False
    edge_warning: bool = False
    gesture_warning: bool = False
    selected_handedness: str = ""
    last_action_at: float = 0.0


@dataclass
class DashboardState:
    mode: AppMode = AppMode.HAND
    camera: CameraStatus = field(default_factory=CameraStatus)
    hand: HandControlState = field(default_factory=HandControlState)
    inverse: bool = True
    show_landmarks: bool = True
    scroll_speed: int = 5
    processing_fps: float = 0.0
    latency_ms: float = 0.0
