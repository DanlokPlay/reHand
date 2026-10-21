from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from .config import COMPACT_CONTROL_AREA, EXPANDED_CONTROL_AREA, control_area_for, validated_control_area
from .camera.framing import FULL_FRAME, validated_region
from .storage import write_json


DEFAULT_PATH = Path(os.environ.get('LOCALAPPDATA', Path.home())) / 'reHand' / 'settings.json'


@dataclass(frozen=True)
class Settings:
    source: str = 'camera'
    camera_id: str = ''
    resolution: tuple[int, int] | None = None
    facing: str = 'front'
    inverse_x: bool = True
    skeleton: bool = True
    scroll_speed: int = 5
    pinch_slowdown: int = 0
    drag_release: int = 30
    hand_refiner: bool = False
    finger_flow: bool = False
    phone_fps: int = 0
    phone_resolution: tuple[int, int] | None = None
    phone_zoom: float = 1.0
    phone_front_region: tuple[float, float, float, float] = FULL_FRAME
    phone_back_region: tuple[float, float, float, float] = FULL_FRAME
    control_area: str = 'compact'
    screen_expanded: bool = True
    camera_mode: str = 'auto'
    video_preset: str = 'auto'
    custom_area: tuple[float, float, float, float] = (
        COMPACT_CONTROL_AREA.left, COMPACT_CONTROL_AREA.right,
        COMPACT_CONTROL_AREA.top, COMPACT_CONTROL_AREA.bottom,
    )

    @property
    def active_control_area(self):
        return control_area_for(self.control_area, self.custom_area)

    @property
    def active_phone_region(self):
        return self.phone_front_region if self.facing == 'front' else self.phone_back_region

    @classmethod
    def from_dict(cls, data):
        defaults = cls()
        if not isinstance(data, dict):
            return defaults
        result = {}
        for name in ('inverse_x', 'skeleton', 'screen_expanded','hand_refiner','finger_flow'):
            result[name] = data.get(name) if isinstance(data.get(name), bool) else getattr(defaults, name)
        result['source'] = data.get('source') if data.get('source') in ('camera', 'scrcpy') else 'camera'
        result['facing'] = data.get('facing') if data.get('facing') in ('front', 'back') else 'front'
        result['camera_mode'] = data.get('camera_mode') if data.get('camera_mode') in ('auto', 'smooth', 'smooth_bright') else 'auto'
        result['video_preset'] = (data.get('video_preset') if data.get('video_preset') in ('auto', 'last', 'smooth', 'quality', 'manual')
                                  else 'auto')
        result['camera_id'] = data.get('camera_id') if isinstance(data.get('camera_id'), str) else ''
        area = data.get('control_area')
        result['control_area'] = 'custom' if area in ('custom','expanded') else defaults.control_area
        custom = EXPANDED_CONTROL_AREA if area == 'expanded' else validated_control_area(data.get('custom_area'))
        result['custom_area'] = ((custom.left,custom.right,custom.top,custom.bottom)
                                 if custom is not None else defaults.custom_area)
        speed = data.get('scroll_speed')
        result['scroll_speed'] = speed if type(speed) is int and 1 <= speed <= 20 else defaults.scroll_speed
        slowdown = data.get('pinch_slowdown')
        result['pinch_slowdown'] = (slowdown if type(slowdown) is int and 0 <= slowdown <= 100
                                    else defaults.pinch_slowdown)
        release = data.get('drag_release')
        result['drag_release'] = release if type(release) is int and 0 <= release <= 100 else defaults.drag_release
        fps = data.get('phone_fps')
        result['phone_fps'] = fps if type(fps) is int and fps in (0, 30, 60) else defaults.phone_fps
        zoom = data.get('phone_zoom')
        result['phone_zoom'] = (float(zoom) if type(zoom) in (float, int) and math.isfinite(zoom)
                                and .5 <= zoom <= 4 else 1.0)
        for name in ('phone_front_region', 'phone_back_region'):
            result[name] = validated_region(data.get(name))
        phone_size = data.get('phone_resolution')
        result['phone_resolution'] = (tuple(phone_size) if isinstance(phone_size, (tuple, list))
                                      and len(phone_size) == 2
                                      and all(type(n) is int and 16 <= n <= 16384 for n in phone_size) else None)
        resolution = data.get('resolution')
        result['resolution'] = (tuple(resolution) if isinstance(resolution, (tuple, list)) and len(resolution) == 2
                                and all(type(n) is int and 1 <= n <= 8192 for n in resolution) else None)
        if data.get('video_preset') not in ('auto', 'last', 'smooth', 'quality', 'manual') and (result['resolution'] or result['phone_resolution']):
            result['video_preset'] = 'manual'
        return cls(**result)


class SettingsStore:
    def __init__(self, path=DEFAULT_PATH):
        self.path = Path(path)

    def load(self):
        try:
            return Settings.from_dict(json.loads(self.path.read_text(encoding='utf-8-sig')))
        except (OSError, ValueError, TypeError):
            return Settings()

    def save(self, settings):
        write_json(self.path, asdict(settings))
