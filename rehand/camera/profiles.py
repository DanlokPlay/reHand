from __future__ import annotations

import cv2

from ..config import CAMERA_MINIMUM_FPS
from .models import CameraCandidate, CameraProfile


def camera_fourcc_order(
    is_virtual: bool,
    saved_fourcc: str = "",
) -> tuple[str, ...]:
    """Return FOURCC attempts; an empty value keeps the driver's native mode."""
    preferred = ("", "YUY2", "MJPG") if is_virtual else ("MJPG", "", "YUY2")
    order: list[str] = []
    if saved_fourcc:
        order.append(saved_fourcc)
    for fourcc in preferred:
        if fourcc not in order:
            order.append(fourcc)
    return tuple(order)


def camera_backend_order(profile: CameraProfile | None = None) -> tuple[int, ...]:
    order: list[int] = []
    if profile and profile.measured_fps >= CAMERA_MINIMUM_FPS:
        order.append(profile.backend)
    for backend in (cv2.CAP_MSMF, cv2.CAP_DSHOW, cv2.CAP_ANY):
        if backend not in order:
            order.append(backend)
    return tuple(order)


def choose_best_resolution(
    attempts: tuple[tuple[int, int, int, int], ...] | list[tuple[int, int, int, int]],
) -> tuple[int, int]:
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


def _quality_key(candidate: CameraCandidate) -> tuple[float, ...]:
    at_least_720p = candidate.width >= 1280 and candidate.height >= 720
    fps_score = min(60.0, max(0.0, candidate.measured_fps))
    # 720p is sufficient for the hand model. Once it is available, prefer
    # lower processing latency over pixels produced by virtual upscaling.
    control_resolution_score = -abs(candidate.pixels - 1280 * 720)
    useful_fps_ratio = min(
        1.0,
        candidate.measured_fps / max(1.0, float(candidate.requested_fps)),
    )
    return (
        1.0 if candidate.stable else 0.0,
        max(0.0, min(1.0, candidate.read_success_ratio)),
        1.0 if at_least_720p else 0.0,
        fps_score,
        useful_fps_ratio,
        float(control_resolution_score),
        -max(0.0, candidate.frame_age_p95_ms),
        -float(max(0, candidate.pixels - 1920 * 1080)),
    )


def rank_camera_candidates(
    candidates: tuple[CameraCandidate, ...] | list[CameraCandidate],
) -> list[CameraCandidate]:
    return sorted(candidates, key=_quality_key, reverse=True)


def choose_camera_candidate(
    candidates,
    minimum_fps: float = CAMERA_MINIMUM_FPS,
) -> CameraCandidate | None:
    """Compatibility selector used by the existing startup path.

    It keeps the previous priority behavior for callers that submit an ordered
    probe list. The new camera chooser uses ``rank_camera_candidates``.
    """
    candidates = tuple(candidates)
    for candidate in candidates:
        if candidate.measured_fps >= minimum_fps:
            return candidate
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda candidate: (candidate.measured_fps, candidate.pixels),
    )


def choose_best_camera_candidate(
    candidates: tuple[CameraCandidate, ...] | list[CameraCandidate],
) -> CameraCandidate | None:
    ranked = rank_camera_candidates(candidates)
    return ranked[0] if ranked else None
