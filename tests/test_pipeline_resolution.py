import numpy as np

from rehand.hand.cursor import RelativeCursorMapper, ScreenRect
from rehand.hand.pipeline import HandTrackingPipeline

from .test_hand_pipeline import FakeLandmarker, packet


class RecordingLandmarker(FakeLandmarker):
    def __init__(self, packets=()):
        super().__init__(packets)
        self.submitted_shape = None

    def submit(self, frame, _timestamp):
        self.submitted_shape = frame.shape


def test_large_camera_frame_is_downscaled_without_changing_aspect_ratio():
    landmarker = RecordingLandmarker([packet(1.0)])
    mapper = RelativeCursorMapper(ScreenRect(0, 0, 1920, 1080), inverse_x=False)
    pipeline = HandTrackingPipeline(landmarker, mapper)

    pipeline.process(
        np.zeros((2160, 3840, 3), dtype=np.uint8),
        1.0,
        current_cursor=(0, 0),
        now=1.0,
    )

    assert landmarker.submitted_shape == (720, 1280, 3)
