from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np

from ..config import (
    CAMERA_CANDIDATE_MODES,
    CAMERA_INDEX,
    CAMERA_MINIMUM_FPS,
    CAMERA_PROFILE_PATH,
    CAMERA_TARGET_FPS,
)
from ..state import CameraStatus, StartupStage
from .models import CameraCandidate, CameraProfile, CameraSource, CapturedFrame
from .profiles import (
    camera_backend_order,
    camera_fourcc_order,
    choose_best_camera_candidate,
)


ProgressCallback = Callable[[StartupStage], None]


@dataclass(frozen=True)
class CameraProbe:
    width: int = 0
    height: int = 0
    measured_fps: float = 0.0
    read_success_ratio: float = 0.0
    frame: Any = None
    timestamp: float = 0.0
    placeholder: bool = False


def normalize_camera_frame(frame):
    """Return an 8-bit BGR frame or ``None`` for an unsupported layout."""
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        return None
    if frame.dtype != np.uint8:
        return None
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if frame.ndim != 3:
        return None
    channels = frame.shape[2]
    if channels == 1:
        return cv2.cvtColor(frame[:, :, 0], cv2.COLOR_GRAY2BGR)
    if channels == 3:
        return frame
    if channels == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    return None


def is_virtual_camera_placeholder(frame) -> bool:
    """Recognize the uniform green frame emitted by an unsynced virtual camera."""
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
        return False
    # Sampling keeps validation inexpensive even for a 4K virtual source.
    sample = frame[:: max(1, frame.shape[0] // 90), :: max(1, frame.shape[1] // 160)]
    pixels = sample.reshape(-1, 3).astype(np.float32)
    means = pixels.mean(axis=0)
    deviations = pixels.std(axis=0)
    blue, green, red = (float(value) for value in means)
    return (
        float(deviations.max()) < 1.0
        and green >= 32.0
        and green >= blue + 24.0
        and green >= red + 24.0
    )


def virtual_stream_is_stalled(samples: list[np.ndarray] | tuple[np.ndarray, ...]) -> bool:
    """Return true when a virtual camera repeats one exact preview frame."""
    if len(samples) < 3:
        return False
    first = samples[0]
    return all(np.array_equal(first, sample) for sample in samples[1:])


class LatestFrameBuffer:
    """A one-slot thread-safe buffer that never applies backpressure."""

    def __init__(self) -> None:
        self._condition = threading.Condition(threading.RLock())
        self._latest: CapturedFrame | None = None
        self._sequence = 0
        self._closed = False

    def reset(self) -> None:
        with self._condition:
            self._latest = None
            self._sequence = 0
            self._closed = False
            self._condition.notify_all()

    def publish(self, image, timestamp: float | None = None) -> CapturedFrame:
        timestamp = time.monotonic() if timestamp is None else float(timestamp)
        with self._condition:
            self._sequence += 1
            packet = CapturedFrame(self._sequence, timestamp, image)
            self._latest = packet
            self._condition.notify_all()
            return packet

    def latest(
        self,
        after_sequence: int = 0,
        timeout: float = 0.0,
    ) -> CapturedFrame | None:
        deadline = time.monotonic() + max(0.0, timeout)
        with self._condition:
            while (
                not self._closed
                and (self._latest is None or self._latest.sequence <= after_sequence)
            ):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._condition.wait(remaining)
            if self._latest is None or self._latest.sequence <= after_sequence:
                return None
            return self._latest

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()


class CameraService:
    def __init__(
        self,
        device_index: int = CAMERA_INDEX,
        profile_path: Path = CAMERA_PROFILE_PATH,
        candidate_modes: tuple[tuple[int, int], ...] = CAMERA_CANDIDATE_MODES,
        device_id: str = "",
        device_name: str = "",
        preferred_backend: int | None = None,
        device_sources: tuple[CameraSource, ...] = (),
        is_virtual: bool = False,
        strict_resolution: bool = False,
        use_saved_profile: bool = True,
    ) -> None:
        self.device_index = device_index
        self.device_id = device_id
        self.device_name = device_name
        self.preferred_backend = preferred_backend
        self.device_sources = tuple(device_sources)
        self.is_virtual = bool(is_virtual)
        self.strict_resolution = bool(strict_resolution)
        self.use_saved_profile = bool(use_saved_profile)
        self.profile_path = Path(profile_path)
        self.candidate_modes = candidate_modes
        self.capture: Optional[cv2.VideoCapture] = None
        self.status = CameraStatus(device_id=device_id, device_name=device_name)
        self._prefetched_frame = None
        self._prefetched_timestamp = 0.0
        self._lock = threading.RLock()
        self._reader_thread: Optional[threading.Thread] = None
        self._reader_stop = threading.Event()
        self._buffer = LatestFrameBuffer()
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
            if self.device_id:
                if profile.device_id and profile.device_id != self.device_id:
                    same_device_hint = (
                        profile.device_index == self.device_index
                        and (
                            not profile.device_name
                            or not self.device_name
                            or profile.device_name == self.device_name
                        )
                    )
                    if not same_device_hint:
                        return None
            elif profile.device_index != self.device_index:
                return None
            return profile
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            return None

    def _save_profile(self, profile: CameraProfile) -> None:
        try:
            self.profile_path.parent.mkdir(parents=True, exist_ok=True)
            temp_path = self.profile_path.with_suffix(self.profile_path.suffix + ".tmp")
            temp_path.write_text(
                json.dumps(asdict(profile), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            temp_path.replace(self.profile_path)
        except OSError:
            pass

    def _device_index_for_backend(self, backend: int) -> int:
        for source in self.device_sources:
            if source.backend == backend:
                return source.index
        return self.device_index

    def _open_capture(self, backend: int) -> Optional[cv2.VideoCapture]:
        capture = cv2.VideoCapture(self._device_index_for_backend(backend), backend)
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
        fourcc: str = "",
        sample_count: int = 10,
    ) -> CameraProbe:
        try:
            capture.set(cv2.CAP_PROP_CONVERT_RGB, 1)
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            capture.set(cv2.CAP_PROP_FPS, requested_fps)
            if fourcc:
                capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except (cv2.error, TypeError, ValueError):
            return CameraProbe()
        timestamps: list[float] = []
        actual_width = actual_height = 0
        latest_frame = None
        latest_timestamp = 0.0
        valid_shapes: set[tuple[int, ...]] = set()
        successful_samples = 0
        placeholder_seen = False
        virtual_samples: list[np.ndarray] = []
        total_samples = max(3, sample_count)
        warmup_count = 3
        for index in range(warmup_count + total_samples):
            try:
                ok, raw_frame = capture.read()
            except cv2.error:
                ok, raw_frame = False, None
            captured_at = time.monotonic()
            frame = normalize_camera_frame(raw_frame) if ok else None
            if frame is None:
                continue
            if self.is_virtual and is_virtual_camera_placeholder(frame):
                placeholder_seen = True
                continue
            if index >= warmup_count:
                timestamps.append(captured_at)
                successful_samples += 1
                valid_shapes.add(frame.shape)
                if self.is_virtual:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    virtual_samples.append(
                        cv2.resize(gray, (32, 18), interpolation=cv2.INTER_AREA)
                    )
            latest_frame = frame
            latest_timestamp = captured_at
            actual_height, actual_width = frame.shape[:2]
        if placeholder_seen or virtual_stream_is_stalled(virtual_samples):
            return CameraProbe(placeholder=True)
        if latest_frame is None or successful_samples <= 0 or len(valid_shapes) > 1:
            return CameraProbe()
        measured_fps = 0.0
        if len(timestamps) >= 3:
            elapsed = timestamps[-1] - timestamps[0]
            if elapsed > 1e-6:
                measured_fps = (len(timestamps) - 1) / elapsed
        return CameraProbe(
            width=actual_width,
            height=actual_height,
            measured_fps=measured_fps,
            read_success_ratio=successful_samples / total_samples,
            frame=latest_frame,
            timestamp=latest_timestamp,
        )

    def _activate(
        self,
        capture: cv2.VideoCapture,
        candidate: CameraCandidate,
        used_cached_profile: bool = False,
    ) -> CameraStatus:
        self.capture = capture
        self._save_profile(
            CameraProfile(
                device_index=candidate.device_index,
                backend=candidate.backend,
                fourcc=candidate.fourcc,
                width=candidate.width,
                height=candidate.height,
                requested_fps=candidate.requested_fps,
                measured_fps=candidate.measured_fps,
                device_id=self.device_id,
                device_name=self.device_name,
                read_success_ratio=candidate.read_success_ratio,
                frame_age_p95_ms=candidate.frame_age_p95_ms,
            )
        )
        self.status = CameraStatus(
            stage=StartupStage.READY,
            ready=True,
            width=candidate.width,
            height=candidate.height,
            fps=candidate.measured_fps,
            used_cached_profile=used_cached_profile,
            device_id=self.device_id,
            device_name=self.device_name or f"Камера {self.device_index + 1}",
            backend=candidate.backend,
        )
        self._start_reader(capture)
        return self.status

    def _start_reader(self, capture: cv2.VideoCapture) -> None:
        self._reader_stop.clear()
        self._buffer.reset()
        self._delivered_sequence = 0
        if self._prefetched_frame is not None:
            self._buffer.publish(
                self._prefetched_frame,
                self._prefetched_timestamp or time.monotonic(),
            )
            self._prefetched_frame = None
            self._prefetched_timestamp = 0.0
        self._reader_thread = threading.Thread(
            target=self._reader_loop,
            args=(capture,),
            name="camera-frame-reader",
            daemon=True,
        )
        self._reader_thread.start()

    def _reader_loop(self, capture: cv2.VideoCapture) -> None:
        while not self._reader_stop.is_set():
            try:
                ok, raw_frame = capture.read()
            except cv2.error:
                ok, raw_frame = False, None
            captured_at = time.monotonic()
            if self._reader_stop.is_set():
                break
            frame = normalize_camera_frame(raw_frame) if ok else None
            if frame is None:
                time.sleep(0.005)
                continue
            packet = self._buffer.publish(frame, captured_at)
            with self._lock:
                self.status.last_frame_sequence = packet.sequence
                self.status.last_frame_at = packet.timestamp

    def open(self, callback: Optional[ProgressCallback] = None) -> CameraStatus:
        self.close()
        self._notify(StartupStage.CAMERA, callback)
        profile = self._load_profile() if self.use_saved_profile else None
        backend_order = list(camera_backend_order(profile))
        if self.preferred_backend is not None and (
            profile is None or profile.measured_fps < CAMERA_MINIMUM_FPS
        ):
            backend_order = [self.preferred_backend] + [
                item for item in backend_order if item != self.preferred_backend
            ]
        self._notify(StartupStage.FIRST_FRAME, callback)
        attempts: list[CameraCandidate] = []
        virtual_placeholder_seen = False
        for backend in backend_order:
            self._notify(StartupStage.RESOLUTION, callback)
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
            for fourcc in camera_fourcc_order(self.is_virtual):
                for requested_fps in dict.fromkeys((CAMERA_TARGET_FPS, 30)):
                    for width, height in self.candidate_modes:
                        mode = (width, height, requested_fps, fourcc, False)
                        if mode[:4] not in [existing[:4] for existing in modes]:
                            modes.append(mode)

            placeholder_formats: set[str] = set()
            for width, height, requested_fps, fourcc, cached in modes:
                if fourcc in placeholder_formats:
                    continue
                capture = self._open_capture(backend)
                if capture is None:
                    break
                probe = self._apply_mode(
                    capture,
                    width,
                    height,
                    requested_fps=requested_fps,
                    fourcc=fourcc,
                    sample_count=5 if (width, height) == (
                        profile.width if profile else -1,
                        profile.height if profile else -1,
                    ) else 8,
                )
                if probe.placeholder:
                    virtual_placeholder_seen = True
                    placeholder_formats.add(fourcc)
                    capture.release()
                    continue
                if probe.width <= 0 or probe.height <= 0:
                    capture.release()
                    continue
                if self.strict_resolution and (probe.width, probe.height) != (
                    width,
                    height,
                ):
                    capture.release()
                    continue
                candidate = CameraCandidate(
                    backend=backend,
                    fourcc=fourcc,
                    width=probe.width,
                    height=probe.height,
                    requested_fps=requested_fps,
                    measured_fps=probe.measured_fps,
                    device_index=self._device_index_for_backend(backend),
                    device_id=self.device_id,
                    device_name=self.device_name,
                    read_success_ratio=probe.read_success_ratio,
                )
                attempts.append(candidate)
                exact_stable = (
                    probe.width == width
                    and probe.height == height
                    and candidate.stable
                )
                if exact_stable:
                    self._prefetched_frame = probe.frame
                    self._prefetched_timestamp = probe.timestamp
                    return self._activate(capture, candidate, cached)
                capture.release()

        selected = choose_best_camera_candidate(attempts)
        if selected is None:
            self._prefetched_frame = None
            error = "Камера не найдена или уже используется другим приложением."
            if self.strict_resolution and self.candidate_modes:
                width, height = self.candidate_modes[0]
                error = f"Режим {width}×{height} недоступен для этой камеры."
            elif virtual_placeholder_seen:
                error = (
                    "Виртуальная камера подключена, но не передаёт видео. "
                    "Перезапустите DroidCam Client и попробуйте снова."
                )
            self.status = CameraStatus(
                stage=StartupStage.ERROR,
                error=error,
                device_id=self.device_id,
                device_name=self.device_name,
            )
            return self.status
        capture = self._open_capture(selected.backend)
        if capture is None:
            self.status = CameraStatus(
                stage=StartupStage.ERROR,
                error="Камера перестала отвечать во время настройки.",
                device_id=self.device_id,
                device_name=self.device_name,
            )
            return self.status
        probe = self._apply_mode(
            capture,
            selected.width,
            selected.height,
            selected.requested_fps,
            selected.fourcc,
        )
        fallback = CameraCandidate(
            backend=selected.backend,
            fourcc=selected.fourcc,
            width=probe.width,
            height=probe.height,
            requested_fps=selected.requested_fps,
            measured_fps=probe.measured_fps,
            device_index=self._device_index_for_backend(selected.backend),
            device_id=self.device_id,
            device_name=self.device_name,
            read_success_ratio=probe.read_success_ratio,
        )
        expected_resolution = (selected.width, selected.height)
        if (
            probe.width <= 0
            or probe.height <= 0
            or self.strict_resolution
            and (probe.width, probe.height) != expected_resolution
        ):
            capture.release()
            self.status = CameraStatus(
                stage=StartupStage.ERROR,
                error=(
                    f"Режим {expected_resolution[0]}×{expected_resolution[1]} недоступен."
                    if self.strict_resolution
                    else "Камера подключена, но не удалось получить изображение."
                ),
                device_id=self.device_id,
                device_name=self.device_name,
            )
            return self.status
        self._prefetched_frame = probe.frame
        self._prefetched_timestamp = probe.timestamp
        status = self._activate(capture, fallback)
        status.warning = "Профиль камеры нестабилен; выбран лучший доступный."
        return status

    def read_latest(
        self,
        after_sequence: int = 0,
        timeout: float = 0.20,
    ) -> CapturedFrame | None:
        return self._buffer.latest(after_sequence, timeout)

    def read(self, timeout: float = 0.20):
        packet = self.read_latest(self._delivered_sequence, timeout)
        if packet is None:
            return False, None
        self._delivered_sequence = packet.sequence
        return True, packet.image

    def close(self) -> None:
        self._reader_stop.set()
        self._buffer.close()
        with self._lock:
            capture, self.capture = self.capture, None
            reader, self._reader_thread = self._reader_thread, None
            self._prefetched_frame = None
            self._prefetched_timestamp = 0.0
        if reader is not None and reader is not threading.current_thread():
            reader.join(timeout=0.5)
        if capture is not None:
            capture.release()
        if reader is not None and reader.is_alive() and reader is not threading.current_thread():
            reader.join(timeout=0.5)


class AsyncCameraLoader:
    def __init__(self, service: CameraService) -> None:
        self.service = service
        self.status = CameraStatus(
            device_id=service.device_id,
            device_name=service.device_name,
        )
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
