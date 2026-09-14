from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

import mediapipe as mp
import numpy as np

from ..hand.landmarker import resource_path


DEFAULT_FACE_MODEL = resource_path("assets/face_landmarker.task")


class TasksFaceLandmarker:
    """Compatibility adapter exposing the result shape used by the gaze code."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_FACE_MODEL,
        minimum_detection_confidence: float = 0.5,
        minimum_presence_confidence: float = 0.5,
        minimum_tracking_confidence: float = 0.3,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Не найдена модель лица: {self.model_path}")
        self._last_timestamp_ms = -1
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=minimum_detection_confidence,
            min_face_presence_confidence=minimum_presence_confidence,
            min_tracking_confidence=minimum_tracking_confidence,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self._landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)

    def process(self, rgb_frame):
        if self._landmarker is None:
            return SimpleNamespace(multi_face_landmarks=None)
        image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(rgb_frame),
        )
        timestamp_ms = max(
            self._last_timestamp_ms + 1,
            int(round(time.monotonic() * 1000.0)),
        )
        self._last_timestamp_ms = timestamp_ms
        result = self._landmarker.detect_for_video(image, timestamp_ms)
        faces = [
            SimpleNamespace(landmark=list(points))
            for points in (getattr(result, "face_landmarks", ()) or ())
        ]
        return SimpleNamespace(multi_face_landmarks=faces or None)

    def close(self) -> None:
        landmarker, self._landmarker = self._landmarker, None
        if landmarker is not None:
            landmarker.close()
