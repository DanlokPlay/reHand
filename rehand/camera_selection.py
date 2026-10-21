"""Camera drafts and useful presets, independent of Qt and camera IO."""
from dataclasses import dataclass, replace

CAMERA_FIELDS = ('source', 'camera_id', 'resolution', 'camera_mode', 'facing', 'phone_fps',
                 'phone_resolution', 'phone_zoom', 'video_preset')


@dataclass(frozen=True)
class Preset:
    key: str
    title: str
    resolution: tuple | None = None
    fps: int = 0
    camera_mode: str = 'auto'


def presets(settings, records=(), sizes=(), capabilities=None):
    working = tuple(r for r in records if r.success)
    result = [Preset('auto', 'Автоматически')]
    if working:
        last = working[0]
        result.append(Preset('last', 'Последний рабочий', (last.width, last.height), 60 if last.measured >= 48 else 30))
        fast = max(working, key=lambda r: (r.measured, -r.width*r.height))
        detail = max(working, key=lambda r: r.width*r.height)
        result.extend((Preset('smooth', 'Плавность · проверено', (fast.width, fast.height),
                              60 if fast.measured >= 48 else 30, 'smooth'),
                       Preset('quality', 'Детализация · проверено', (detail.width, detail.height),
                              60 if detail.measured >= 48 else 30)))
    elif settings.source == 'camera':
        result.append(Preset('smooth', 'Плавность', camera_mode='smooth'))
    elif sizes:
        safe = tuple(s for s in sizes if max(s) <= 1920)
        if safe:
            fast = (1280, 720) if (1280, 720) in safe else min(safe, key=lambda s: abs(max(s)-1280))
            has60 = capabilities and (60 in capabilities.fps or any(s == fast for s, _ in capabilities.high_speed))
            result.append(Preset('smooth', 'Плавность · проверить', fast, 60 if has60 else 30))
            result.append(Preset('quality', 'Детализация · проверить', max(safe, key=lambda s: s[0]*s[1]), 30))
    result.append(Preset('manual', 'Вручную'))
    return tuple(result)


def apply_preset(settings, preset):
    if preset.key == 'manual':
        return replace(settings, video_preset='manual')
    if settings.source == 'scrcpy':
        return replace(settings, video_preset=preset.key, phone_resolution=preset.resolution, phone_fps=preset.fps)
    return replace(settings, video_preset=preset.key, resolution=preset.resolution, camera_mode=preset.camera_mode)


class CameraDraft:
    def __init__(self, settings):
        self.base = self.value = settings

    def update(self, **changes):
        self.value = type(self.value).from_dict({**vars(self.value), **changes})

    def choose(self, preset):
        self.value = apply_preset(self.value, preset)

    def changes(self):
        return {name: getattr(self.value, name) for name in CAMERA_FIELDS}

    @property
    def dirty(self):
        return any(getattr(self.value, k) != getattr(self.base, k) for k in CAMERA_FIELDS)
