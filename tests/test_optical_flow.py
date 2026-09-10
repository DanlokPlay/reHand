import cv2
import numpy as np

from rehand.hand.optical_flow import PalmOpticalFlow

from .helpers import v_hand


def textured_frame(seed=7):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(240, 320, 3), dtype=np.uint8)


def test_optical_flow_recovers_translation():
    first = textured_frame()
    matrix = np.float32([[1, 0, 6], [0, 1, -4]])
    second = cv2.warpAffine(first, matrix, (first.shape[1], first.shape[0]))
    flow = PalmOpticalFlow()

    assert flow.seed(first, v_hand(), timestamp=1.0)
    estimate = flow.update(second, timestamp=1.0 + 1 / 60)

    assert estimate.reliable
    assert abs(estimate.dx - 6 / 320) < 0.004
    assert abs(estimate.dy + 4 / 240) < 0.004
    assert estimate.tracked_points >= 6


def test_optical_flow_rejects_textureless_palm():
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    flow = PalmOpticalFlow()

    assert not flow.seed(frame, v_hand(), timestamp=2.0)
    assert not flow.update(frame, timestamp=2.1).reliable
