from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from ..config import TRACKING_TUNING, TrackingTuning


PALM_POLYGON_INDICES = (0, 1, 2, 5, 9, 13, 17)


@dataclass(frozen=True)
class FlowEstimate:
    timestamp: float
    dx: float = 0.0
    dy: float = 0.0
    scale_ratio: float = 1.0
    reliable: bool = False
    tracked_points: int = 0
    inlier_ratio: float = 0.0
    forward_backward_error: float = float("inf")

    @property
    def quality(self) -> float:
        if not self.reliable:
            return 0.0
        error_quality = 1.0 / (1.0 + max(0.0, self.forward_backward_error))
        return max(0.0, min(1.0, self.inlier_ratio * 0.7 + error_quality * 0.3))


def _gray(frame) -> np.ndarray:
    if frame.ndim == 2:
        return frame
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def _normalized_polygon(hand_landmarks, width: int, height: int) -> np.ndarray:
    landmarks = hand_landmarks.landmark
    points = np.array(
        [
            (
                np.clip(landmarks[index].x, 0.0, 1.0) * max(1, width - 1),
                np.clip(landmarks[index].y, 0.0, 1.0) * max(1, height - 1),
            )
            for index in PALM_POLYGON_INDICES
        ],
        dtype=np.float32,
    )
    return cv2.convexHull(points).reshape(-1, 2)


class PalmOpticalFlow:
    def __init__(self, tuning: TrackingTuning = TRACKING_TUNING) -> None:
        self.tuning = tuning
        self.previous_gray: np.ndarray | None = None
        self.previous_points: np.ndarray | None = None
        self.previous_timestamp: float | None = None
        self.palm_scale_pixels = 1.0

    @property
    def seeded(self) -> bool:
        return self.previous_gray is not None and self.previous_points is not None

    def reset(self) -> None:
        self.previous_gray = None
        self.previous_points = None
        self.previous_timestamp = None
        self.palm_scale_pixels = 1.0

    def seed(self, frame, hand_landmarks, timestamp: float) -> bool:
        gray = _gray(frame)
        height, width = gray.shape[:2]
        polygon = _normalized_polygon(hand_landmarks, width, height)
        if len(polygon) < 3 or cv2.contourArea(polygon) < 24.0:
            self.reset()
            return False
        mask = np.zeros_like(gray, dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.round(polygon).astype(np.int32), 255)
        points = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=self.tuning.flow_target_points,
            qualityLevel=0.008,
            minDistance=4.0,
            mask=mask,
            blockSize=5,
            useHarrisDetector=False,
        )
        if points is None or len(points) < self.tuning.flow_minimum_points:
            self.reset()
            return False
        bounds = cv2.boundingRect(np.round(polygon).astype(np.int32))
        self.palm_scale_pixels = max(1.0, math.hypot(bounds[2], bounds[3]))
        self.previous_gray = gray.copy()
        self.previous_points = points.astype(np.float32)
        self.previous_timestamp = float(timestamp)
        return True

    def update(self, frame, timestamp: float) -> FlowEstimate:
        timestamp = float(timestamp)
        if not self.seeded:
            return FlowEstimate(timestamp)
        current_gray = _gray(frame)
        previous_points = self.previous_points
        assert self.previous_gray is not None
        assert previous_points is not None
        next_points, forward_status, _ = cv2.calcOpticalFlowPyrLK(
            self.previous_gray,
            current_gray,
            previous_points,
            None,
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 24, 0.01),
        )
        if next_points is None or forward_status is None:
            self.reset()
            return FlowEstimate(timestamp)
        back_points, backward_status, _ = cv2.calcOpticalFlowPyrLK(
            current_gray,
            self.previous_gray,
            next_points,
            None,
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 24, 0.01),
        )
        if back_points is None or backward_status is None:
            self.reset()
            return FlowEstimate(timestamp)

        old = previous_points.reshape(-1, 2)
        new = next_points.reshape(-1, 2)
        back = back_points.reshape(-1, 2)
        status = forward_status.reshape(-1).astype(bool) & backward_status.reshape(-1).astype(bool)
        fb_error = np.linalg.norm(back - old, axis=1)
        error_limit = max(
            self.tuning.flow_max_fb_error_pixels,
            self.palm_scale_pixels * self.tuning.flow_max_fb_error_palm_ratio,
        )
        candidates = status & np.isfinite(fb_error) & (fb_error <= error_limit)
        candidate_count = int(np.count_nonzero(candidates))
        if candidate_count < self.tuning.flow_minimum_points:
            self.reset()
            return FlowEstimate(
                timestamp,
                tracked_points=candidate_count,
                inlier_ratio=candidate_count / max(1, len(old)),
                forward_backward_error=(
                    float(np.median(fb_error[candidates])) if candidate_count else float("inf")
                ),
            )

        displacement = new[candidates] - old[candidates]
        median_delta = np.median(displacement, axis=0)
        residual = np.linalg.norm(displacement - median_delta, axis=1)
        residual_limit = max(2.0, self.palm_scale_pixels * 0.04)
        robust_mask = residual <= residual_limit
        source_indices = np.flatnonzero(candidates)
        inlier_indices = source_indices[robust_mask]
        inlier_count = len(inlier_indices)
        inlier_ratio = inlier_count / max(1, candidate_count)
        median_fb_error = float(np.median(fb_error[inlier_indices])) if inlier_count else float("inf")
        reliable = (
            inlier_count >= self.tuning.flow_minimum_points
            and inlier_ratio >= self.tuning.flow_minimum_inlier_ratio
            and median_fb_error <= error_limit
        )
        if not reliable:
            self.reset()
            return FlowEstimate(
                timestamp,
                tracked_points=inlier_count,
                inlier_ratio=inlier_ratio,
                forward_backward_error=median_fb_error,
            )

        old_inliers = old[inlier_indices]
        new_inliers = new[inlier_indices]
        delta = np.median(new_inliers - old_inliers, axis=0)
        old_center = np.median(old_inliers, axis=0)
        new_center = np.median(new_inliers, axis=0)
        old_radius = np.linalg.norm(old_inliers - old_center, axis=1)
        new_radius = np.linalg.norm(new_inliers - new_center, axis=1)
        valid_radius = old_radius > 1.0
        scale_ratio = 1.0
        if np.count_nonzero(valid_radius) >= self.tuning.flow_minimum_points:
            scale_ratio = float(np.median(new_radius[valid_radius] / old_radius[valid_radius]))
            scale_ratio = float(np.clip(scale_ratio, 0.80, 1.25))

        height, width = current_gray.shape[:2]
        self.previous_gray = current_gray.copy()
        self.previous_points = new_inliers.reshape(-1, 1, 2).astype(np.float32)
        self.previous_timestamp = timestamp
        self.palm_scale_pixels *= scale_ratio
        return FlowEstimate(
            timestamp=timestamp,
            dx=float(delta[0]) / max(1, width),
            dy=float(delta[1]) / max(1, height),
            scale_ratio=scale_ratio,
            reliable=True,
            tracked_points=inlier_count,
            inlier_ratio=inlier_ratio,
            forward_backward_error=median_fb_error,
        )
