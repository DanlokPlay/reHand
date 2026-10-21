"""Remember measured modes locally; advertised sizes are never marked tested."""
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import threading
import time

from ..storage import write_json


def phone_key(serial, facing):
    digest = hashlib.sha256(str(serial).encode()).hexdigest()[:16]
    return f'phone:{digest}:{facing}'


@dataclass(frozen=True)
class ModeRecord:
    width: int
    height: int
    fps: int
    measured: float
    success: bool
    reason: str = ''
    capture_fps: int = 0
    high_speed: bool = False
    encoder: str = ''
    updated: float = 0

    @property
    def identity(self):
        return self.width, self.height, self.fps, self.capture_fps, self.high_speed, self.encoder


class ModeHistory:
    def __init__(self, path=None):
        self.path = Path(path) if path is not None else None
        self.lock = threading.RLock()
        self._records = {}
        if self.path:
            try:
                raw = json.loads(self.path.read_text(encoding='utf-8'))
                for key, values in raw.get('devices', {}).items():
                    if not isinstance(key, str) or not isinstance(values, list):
                        continue
                    records = []
                    for value in values[:64]:
                        try:
                            record = ModeRecord(**value)
                            if (type(record.width) is int and type(record.height) is int
                                    and 16 <= record.width <= 16384 and 16 <= record.height <= 16384
                                    and type(record.fps) is int and 0 < record.fps <= 1000
                                    and type(record.success) is bool and math.isfinite(record.measured)
                                    and 0 <= record.measured <= 1000 and math.isfinite(record.updated)):
                                records.append(record)
                        except (TypeError, ValueError, OverflowError):
                            continue
                    self._records[key] = records
            except (OSError, ValueError, TypeError, AttributeError):
                pass

    def records(self, key):
        # Writers replace each list atomically; UI reads never wait for disk IO.
        return tuple(self._records.get(key, ()))

    def remember(self, key, record):
        if not key:
            return
        with self.lock:
            rows = [row for row in self._records.get(key, ()) if row.identity != record.identity]
            rows.insert(0, record)
            self._records[key] = rows[:64]
            if self.path:
                # A history write must not prevent a working camera from starting.
                try:
                    write_json(self.path, dict(devices={k: [asdict(r) for r in v]
                                                       for k, v in list(self._records.items())[-32:]}))
                except OSError:
                    pass

    def record_status(self, status):
        if status.ready and status.width and status.height:
            self.remember(status.device_id, ModeRecord(status.width, status.height,
                          max(1, round(status.fps)), round(status.fps, 2), True, updated=time.time()))

    def ordered(self, key, profiles, requested_fps=0):
        records = self.records(key)
        def priority(profile):
            identity = (*(profile.size or (0, 0)), profile.output_fps, profile.capture_fps,
                        profile.high_speed, profile.encoder or '')
            row = next((r for r in records if r.identity == identity), None)
            rate = 0 if requested_fps != 60 or profile.output_fps == 60 else 1
            return rate, 0 if row and row.success else 2 if row else 1, -(row.updated if row and row.success else 0)
        return tuple(sorted(profiles, key=priority))
