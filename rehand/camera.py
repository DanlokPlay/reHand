from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable, Optional

import cv2

from .config import CAMERA_CANDIDATE_MODES, CAMERA_INDEX, CAMERA_PROFILE_PATH
from .state import CameraStatus, StartupStage


ProgressCallback = Callable[[StartupStage], None]


@dataclass(frozen=True)
class CameraProfile:
    device_index: int
    backend: int
    fourcc: str
    width: int
    height: int


def choose_best_resolution(
    attempts: Iterable[tuple[int, int, int, int]],
) -> tuple[int, int]:
    """Select an exact requested mode first, otherwise the largest actual frame."""
    best = (0, 0)
    best_pixels = 0
    for requested_width, requested_height, actual_width, actual_height in attempts:
        if actual_width <= 0 or actual_height <= 0:
            continue
        if (actual_width, actual_height) == (requested_width, requested_height):
            return actual_width, actual_height
        pixels = actual_width * actual_height
        if pixels > best_pixels:
            best = (actual_width, actual_height)
            best_pixels = pixels
    return best


class CameraService:
    def __init__(
        self,
        device_index: int = CAMERA_INDEX,
        profile_path: Path = CAMERA_PROFILE_PATH,
        candidate_modes: tuple[tuple[int, int], ...] = CAMERA_CANDIDATE_MODES,
    ) -> None:
        self.device_index = device_index
        self.profile_path = Path(profile_path)
        self.candidate_modes = candidate_modes
        self.capture: Optional[cv2.VideoCapture] = None
        self.status = CameraStatus()
        self._prefetched_frame = None
        self._lock = threading.RLock()

    def _notify(self, stage: StartupStage, callback: Optional[ProgressCallback]) -> None:
        with self._lock:
            self.status.stage = stage
        if callback:
            callback(stage)

    def _load_profile(self) -> Optional[CameraProfile]:
        try:
            data = json.loads(self.profile_path.read_text(encoding="utf-8"))
            profile = CameraProfile(**data)
            if profile.device_index != self.device_index:
                return None
            return profile
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            return None

    def _save_profile(self, profile: CameraProfile) -> None:
        try:
            temp_path = self.profile_path.with_suffix(self.profile_path.suffix + ".tmp")
            temp_path.write_text(
                json.dumps(asdict(profile), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            temp_path.replace(self.profile_path)
        except OSError:
            pass

    def _open_capture(self, backend: int) -> Optional[cv2.VideoCapture]:
        capture = cv2.VideoCapture(self.device_index, backend)
        if capture.isOpened():
            return capture
        capture.release()
        return None

    def _read_actual_size(self, capture: cv2.VideoCapture):
        for _ in range(2):
            ok, frame = capture.read()
            if ok and frame is not None:
                self._prefetched_frame = frame
                height, width = frame.shape[:2]
                return width, height
        return 0, 0

    def _apply_mode(
        self, capture: cv2.VideoCapture, width: int, height: int, fourcc: str = "MJPG"
    ) -> tuple[int, int]:
        capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return self._read_actual_size(capture)

    def open(self, callback: Optional[ProgressCallback] = None) -> CameraStatus:
        self.close()
        self._notify(StartupStage.CAMERA, callback)
        profile = self._load_profile()
        backend_order = []
        if profile:
            backend_order.append(profile.backend)
        for backend in (cv2.CAP_DSHOW, cv2.CAP_ANY):
            if backend not in backend_order:
                backend_order.append(backend)

        capture = None
        backend_used = cv2.CAP_ANY
        for backend in backend_order:
            capture = self._open_capture(backend)
            if capture is not None:
                backend_used = backend
                break
        if capture is None:
            self.status = CameraStatus(
                stage=StartupStage.ERROR,
                error="Камера не найдена или уже используется другим приложением.",
            )
            return self.status

        self.capture = capture
        self._notify(StartupStage.RESOLUTION, callback)
        if profile and profile.backend == backend_used:
            actual = self._apply_mode(
                capture, profile.width, profile.height, profile.fourcc
            )
            if actual == (profile.width, profile.height):
                self.status = CameraStatus(
                    stage=StartupStage.READY,
                    ready=True,
                    width=actual[0],
                    height=actual[1],
                    fps=float(capture.get(cv2.CAP_PROP_FPS) or 0.0),
                    used_cached_profile=True,
                )
                return self.status

        attempts: list[tuple[int, int, int, int]] = []
        selected = (0, 0)
        for requested_width, requested_height in self.candidate_modes:
            actual_width, actual_height = self._apply_mode(
                capture, requested_width, requested_height
            )
            attempts.append(
                (requested_width, requested_height, actual_width, actual_height)
            )
            selected = choose_best_resolution(attempts)
            if selected == (requested_width, requested_height):
                break

        if selected == (0, 0):
            selected = self._apply_mode(capture, 640, 480)
        if selected == (0, 0):
            self.close()
            self.status = CameraStatus(
                stage=StartupStage.ERROR,
                error="Камера подключена, но не удалось получить изображение.",
            )
            return self.status

        if self._prefetched_frame is None or (
            self._prefetched_frame.shape[1], self._prefetched_frame.shape[0]
        ) != selected:
            selected = self._apply_mode(capture, selected[0], selected[1])

        self._save_profile(
            CameraProfile(
                device_index=self.device_index,
                backend=backend_used,
                fourcc="MJPG",
                width=selected[0],
                height=selected[1],
            )
        )
        self.status = CameraStatus(
            stage=StartupStage.READY,
            ready=True,
            width=selected[0],
            height=selected[1],
            fps=float(capture.get(cv2.CAP_PROP_FPS) or 0.0),
        )
        return self.status

    def read(self):
        with self._lock:
            if self._prefetched_frame is not None:
                frame = self._prefetched_frame
                self._prefetched_frame = None
                return True, frame
            capture = self.capture
        if capture is None or not capture.isOpened():
            return False, None
        return capture.read()

    def close(self) -> None:
        with self._lock:
            capture, self.capture = self.capture, None
            self._prefetched_frame = None
        if capture is not None:
            capture.release()


class AsyncCameraLoader:
    def __init__(self, service: CameraService) -> None:
        self.service = service
        self.status = CameraStatus()
        self.done = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self.done.clear()
        self._thread = threading.Thread(target=self._run, name="camera-loader", daemon=True)
        self._thread.start()

    def _set_stage(self, stage: StartupStage) -> None:
        with self._lock:
            self.status.stage = stage

    def _run(self) -> None:
        try:
            status = self.service.open(self._set_stage)
            with self._lock:
                self.status = status
        finally:
            self.done.set()

    def snapshot(self) -> CameraStatus:
        with self._lock:
            return CameraStatus(**vars(self.status))
