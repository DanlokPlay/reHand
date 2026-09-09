from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable, Optional

import cv2

from .config import (
    CAMERA_CANDIDATE_MODES,
    CAMERA_INDEX,
    CAMERA_MINIMUM_FPS,
    CAMERA_PROFILE_PATH,
    CAMERA_TARGET_FPS,
)
from .state import CameraStatus, StartupStage


ProgressCallback = Callable[[StartupStage], None]


@dataclass(frozen=True)
class CameraProfile:
    device_index: int
    backend: int
    fourcc: str
    width: int
    height: int
    requested_fps: int
    measured_fps: float


@dataclass(frozen=True)
class CameraCandidate:
    backend: int
    fourcc: str
    width: int
    height: int
    requested_fps: int
    measured_fps: float


def camera_backend_order(profile: Optional[CameraProfile] = None) -> tuple[int, ...]:
    order: list[int] = []
    if profile and profile.measured_fps >= CAMERA_MINIMUM_FPS:
        order.append(profile.backend)
    for backend in (cv2.CAP_MSMF, cv2.CAP_DSHOW, cv2.CAP_ANY):
        if backend not in order:
            order.append(backend)
    return tuple(order)


def choose_camera_candidate(
    candidates: Iterable[CameraCandidate],
    minimum_fps: float = CAMERA_MINIMUM_FPS,
) -> Optional[CameraCandidate]:
    """Keep backend/mode priority when fast enough, otherwise use the fastest fallback."""
    candidates = tuple(candidates)
    for candidate in candidates:
        if candidate.measured_fps >= minimum_fps:
            return candidate
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda candidate: (
            candidate.measured_fps,
            candidate.width * candidate.height,
        ),
    )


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
        self._frame_ready = threading.Condition(self._lock)
        self._reader_thread: Optional[threading.Thread] = None
        self._reader_stop = threading.Event()
        self._latest_frame = None
        self._frame_sequence = 0
        self._delivered_sequence = 0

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

    def _apply_mode(
        self,
        capture: cv2.VideoCapture,
        width: int,
        height: int,
        requested_fps: int = CAMERA_TARGET_FPS,
        fourcc: str = "MJPG",
        sample_count: int = 10,
    ) -> tuple[int, int, float]:
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        capture.set(cv2.CAP_PROP_FPS, requested_fps)
        capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        timestamps: list[float] = []
        actual_width = actual_height = 0
        warmup_count = 3
        for index in range(warmup_count + max(3, sample_count)):
            ok, frame = capture.read()
            if not ok or frame is None:
                continue
            if index >= warmup_count:
                timestamps.append(time.perf_counter())
            self._prefetched_frame = frame
            actual_height, actual_width = frame.shape[:2]
        measured_fps = 0.0
        if len(timestamps) >= 3:
            elapsed = timestamps[-1] - timestamps[0]
            if elapsed > 1e-6:
                measured_fps = (len(timestamps) - 1) / elapsed
        return actual_width, actual_height, measured_fps

    def _activate(
        self,
        capture: cv2.VideoCapture,
        candidate: CameraCandidate,
        used_cached_profile: bool = False,
    ) -> CameraStatus:
        self.capture = capture
        self._save_profile(
            CameraProfile(
                device_index=self.device_index,
                backend=candidate.backend,
                fourcc=candidate.fourcc,
                width=candidate.width,
                height=candidate.height,
                requested_fps=candidate.requested_fps,
                measured_fps=candidate.measured_fps,
            )
        )
        self.status = CameraStatus(
            stage=StartupStage.READY,
            ready=True,
            width=candidate.width,
            height=candidate.height,
            fps=candidate.measured_fps,
            used_cached_profile=used_cached_profile,
        )
        self._start_reader(capture)
        return self.status

    def _start_reader(self, capture: cv2.VideoCapture) -> None:
        self._reader_stop.clear()
        with self._frame_ready:
            self._latest_frame = None
            self._frame_sequence = 0
            self._delivered_sequence = 0
        self._reader_thread = threading.Thread(
            target=self._reader_loop,
            args=(capture,),
            name="camera-frame-reader",
            daemon=True,
        )
        self._reader_thread.start()

    def _reader_loop(self, capture: cv2.VideoCapture) -> None:
        while not self._reader_stop.is_set():
            with self._frame_ready:
                while (
                    self._frame_sequence > self._delivered_sequence
                    and not self._reader_stop.is_set()
                ):
                    self._frame_ready.wait(timeout=0.10)
            if self._reader_stop.is_set():
                break
            ok, frame = capture.read()
            if self._reader_stop.is_set():
                break
            if not ok or frame is None:
                with self._frame_ready:
                    self._frame_ready.notify_all()
                time.sleep(0.01)
                continue
            with self._frame_ready:
                self._latest_frame = frame
                self._frame_sequence += 1
                self._frame_ready.notify_all()

    def open(self, callback: Optional[ProgressCallback] = None) -> CameraStatus:
        self.close()
        self._notify(StartupStage.CAMERA, callback)
        profile = self._load_profile()
        backend_order = camera_backend_order(profile)
        self._notify(StartupStage.RESOLUTION, callback)
        attempts: list[CameraCandidate] = []
        for backend in backend_order:
            capture = self._open_capture(backend)
            if capture is None:
                continue
            modes: list[tuple[int, int, int, str, bool]] = []
            if profile and profile.backend == backend:
                modes.append(
                    (
                        profile.width,
                        profile.height,
                        profile.requested_fps,
                        profile.fourcc,
                        True,
                    )
                )
            for width, height in self.candidate_modes:
                mode = (width, height, CAMERA_TARGET_FPS, "MJPG", False)
                if mode[:2] not in [existing[:2] for existing in modes]:
                    modes.append(mode)

            for width, height, requested_fps, fourcc, cached in modes:
                actual_width, actual_height, measured_fps = self._apply_mode(
                    capture,
                    width,
                    height,
                    requested_fps=requested_fps,
                    fourcc=fourcc,
                )
                if actual_width <= 0 or actual_height <= 0:
                    continue
                candidate = CameraCandidate(
                    backend=backend,
                    fourcc=fourcc,
                    width=actual_width,
                    height=actual_height,
                    requested_fps=requested_fps,
                    measured_fps=measured_fps,
                )
                attempts.append(candidate)
                if measured_fps >= CAMERA_MINIMUM_FPS:
                    return self._activate(capture, candidate, cached)
            capture.release()

        selected = choose_camera_candidate(attempts)
        if selected is None:
            self._prefetched_frame = None
            self.status = CameraStatus(
                stage=StartupStage.ERROR,
                error="Камера не найдена или уже используется другим приложением.",
            )
            return self.status
        capture = self._open_capture(selected.backend)
        if capture is None:
            self.status = CameraStatus(
                stage=StartupStage.ERROR,
                error="Камера перестала отвечать во время настройки.",
            )
            return self.status
        actual_width, actual_height, measured_fps = self._apply_mode(
            capture,
            selected.width,
            selected.height,
            selected.requested_fps,
            selected.fourcc,
        )
        fallback = CameraCandidate(
            backend=selected.backend,
            fourcc=selected.fourcc,
            width=actual_width,
            height=actual_height,
            requested_fps=selected.requested_fps,
            measured_fps=measured_fps,
        )
        if actual_width <= 0 or actual_height <= 0:
            capture.release()
            self.status = CameraStatus(
                stage=StartupStage.ERROR,
                error="Камера подключена, но не удалось получить изображение.",
            )
            return self.status
        return self._activate(capture, fallback)

    def read(self, timeout: float = 0.20):
        with self._frame_ready:
            if self._prefetched_frame is not None:
                frame = self._prefetched_frame
                self._prefetched_frame = None
                return True, frame
            capture = self.capture
            if capture is None or not capture.isOpened():
                return False, None
            if self._frame_sequence <= self._delivered_sequence:
                self._frame_ready.wait(timeout=max(0.0, timeout))
            if self._frame_sequence <= self._delivered_sequence or self._latest_frame is None:
                return False, None
            self._delivered_sequence = self._frame_sequence
            self._frame_ready.notify_all()
            return True, self._latest_frame

    def close(self) -> None:
        self._reader_stop.set()
        with self._frame_ready:
            capture, self.capture = self.capture, None
            reader, self._reader_thread = self._reader_thread, None
            self._prefetched_frame = None
            self._latest_frame = None
            self._frame_ready.notify_all()
        if reader is not None and reader is not threading.current_thread():
            reader.join(timeout=0.5)
        if capture is not None:
            capture.release()
        if reader is not None and reader.is_alive() and reader is not threading.current_thread():
            reader.join(timeout=0.5)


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
