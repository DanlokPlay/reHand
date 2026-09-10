from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from threading import RLock


class TrackingDiagnostics:
    """Small metadata-only flight recorder; it never receives camera images."""

    def __init__(
        self,
        maximum_events: int = 1200,
        output_path: str | Path | None = None,
    ) -> None:
        self._events: deque[dict] = deque(maxlen=max(1, int(maximum_events)))
        self.output_path = Path(output_path) if output_path is not None else None
        self._lock = RLock()

    def record(self, **values) -> None:
        forbidden = {"frame", "image", "pixels", "video"}
        clean = {key: value for key, value in values.items() if key not in forbidden}
        with self._lock:
            self._events.append(clean)

    def snapshot(self) -> tuple[dict, ...]:
        with self._lock:
            return tuple(dict(event) for event in self._events)

    def flush(self) -> None:
        if self.output_path is None:
            return
        events = self.snapshot()
        try:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.output_path.with_suffix(self.output_path.suffix + ".tmp")
            with temporary.open("w", encoding="utf-8") as stream:
                for event in events:
                    stream.write(json.dumps(event, ensure_ascii=False) + "\n")
            temporary.replace(self.output_path)
        except OSError:
            return
