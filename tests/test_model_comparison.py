import cv2
import numpy as np
import pytest

from rehand.training.model_comparison import square_crop, restore_uv, restore_centered_uv, temporal_window
from rehand.training.experiment_data import transform_xy


@pytest.mark.parametrize('mirror', [False, True])
def test_research_crop_restores_source_joints_at_edges(mirror):
    points = np.array([(i*2-10, i*3-8) for i in range(21)], np.float32)
    row = {'annotation': {'proposals': [{'provider': 'MP forward', 'xy': points.tolist()}]}}
    image = np.zeros((80, 90, 3), np.uint8)
    crop, inverse = square_crop(image, row, 224, mirror=mirror)
    matrix = cv2.invertAffineTransform(inverse)
    uv = transform_xy(points, matrix)/224
    assert crop.shape == (224, 224, 3)
    np.testing.assert_allclose(restore_uv(uv, inverse, 224), points, atol=1e-5)


def test_research_crop_changes_channels_without_changing_geometry():
    points = [[10, 10], [30, 30]]*10+[[20, 20]]
    row = {'annotation': {'proposals': [{'provider': 'MP forward', 'xy': points}]}}
    image = np.full((50, 50, 3), [17, 31, 89], np.uint8)
    bgr, inv1 = square_crop(image, row, 128)
    rgb, inv2 = square_crop(image, row, 128, rgb=True)
    np.testing.assert_array_equal(rgb, bgr[:, :, ::-1])
    np.testing.assert_array_equal(inv1, inv2)


@pytest.mark.parametrize('mirror', [False, True])
def test_centered_projection_restores_corners_center_and_outside_crop(mirror):
    # Coordinate conventions differ from restore_uv: zero is the crop center.
    uv = np.array([[-.5, -.5], [.5, .5], [0, 0], [.75, -.75]]*5+[[0, 0]])
    source = restore_centered_uv(uv, [100, 200], 80, mirror=mirror)
    expected = np.array([[60, 160], [140, 240], [100, 200], [160, 140]]*5+[[100, 200]])
    if mirror:
        expected[:, 0] = 200-expected[:, 0]
    np.testing.assert_allclose(source, expected)


@pytest.mark.parametrize('side', [0, -1, np.nan, np.inf])
def test_centered_projection_rejects_invalid_roi(side):
    with pytest.raises(ValueError):
        restore_centered_uv(np.zeros((21, 2)), [100, 200], side)


def test_omni_author_window_has_exactly_four_past_and_four_future_samples():
    np.testing.assert_array_equal(temporal_window(50,101),[10,20,30,40,50,60,70,80,90])


@pytest.mark.parametrize('index',[0,3,40,50,99])
def test_omni_future_clamped_trial_never_reads_a_future_frame(index):
    window=temporal_window(index,100,lookahead=False)
    assert len(window)==9 and window[4]==index
    assert window.min()>=0 and window.max()<=index
    np.testing.assert_array_equal(window[5:],np.repeat(index,4))
