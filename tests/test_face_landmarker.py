import hashlib
from types import SimpleNamespace

import numpy as np

from rehand.gaze.landmarker import DEFAULT_FACE_MODEL, TasksFaceLandmarker


def test_official_face_landmarker_model_is_present_and_verified():
    digest = hashlib.sha256(DEFAULT_FACE_MODEL.read_bytes()).hexdigest()

    assert digest == "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"


def test_face_result_is_adapted_to_existing_gaze_shape():
    adapter = object.__new__(TasksFaceLandmarker)
    adapter._last_timestamp_ms = -1
    points = [SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(478)]
    adapter._landmarker = SimpleNamespace(
        detect_for_video=lambda _image, _timestamp: SimpleNamespace(
            face_landmarks=[points]
        )
    )

    result = adapter.process(np.zeros((32, 32, 3), dtype=np.uint8))

    assert len(result.multi_face_landmarks) == 1
    assert len(result.multi_face_landmarks[0].landmark) == 478
