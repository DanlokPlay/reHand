import threading

import numpy as np

from rehand.camera import (
    LatestFrameBuffer,
    is_virtual_camera_placeholder,
    normalize_camera_frame,
    virtual_stream_is_stalled,
)


def test_latest_frame_buffer_drops_intermediate_frames():
    buffer = LatestFrameBuffer()
    first = buffer.publish(np.zeros((2, 2, 3), dtype=np.uint8), timestamp=1.0)
    buffer.publish(np.ones((2, 2, 3), dtype=np.uint8), timestamp=2.0)
    last = buffer.publish(np.full((2, 2, 3), 2, dtype=np.uint8), timestamp=3.0)

    packet = buffer.latest(after_sequence=first.sequence)

    assert packet is not None
    assert packet.sequence == last.sequence
    assert packet.timestamp == 3.0
    assert int(packet.image[0, 0, 0]) == 2


def test_latest_frame_buffer_close_unblocks_waiter():
    buffer = LatestFrameBuffer()
    finished = threading.Event()

    def wait_for_frame():
        assert buffer.latest(after_sequence=0, timeout=2.0) is None
        finished.set()

    waiter = threading.Thread(target=wait_for_frame)
    waiter.start()
    buffer.close()
    waiter.join(timeout=0.5)

    assert finished.is_set()


def test_camera_frame_normalizer_keeps_bgr_without_copy():
    frame = np.zeros((4, 5, 3), dtype=np.uint8)

    assert normalize_camera_frame(frame) is frame


def test_camera_frame_normalizer_converts_gray_and_bgra():
    gray = np.full((4, 5), 10, dtype=np.uint8)
    bgra = np.zeros((4, 5, 4), dtype=np.uint8)
    bgra[:, :, :3] = (3, 7, 11)

    normalized_gray = normalize_camera_frame(gray)
    normalized_bgra = normalize_camera_frame(bgra)

    assert normalized_gray.shape == (4, 5, 3)
    assert normalized_gray[0, 0].tolist() == [10, 10, 10]
    assert normalized_bgra.shape == (4, 5, 3)
    assert normalized_bgra[0, 0].tolist() == [3, 7, 11]


def test_camera_frame_normalizer_rejects_unsupported_layouts():
    assert normalize_camera_frame(np.zeros((4, 5, 2), dtype=np.uint8)) is None
    assert normalize_camera_frame(np.zeros((4, 5, 3), dtype=np.uint16)) is None


def test_uniform_droidcam_green_frame_is_detected_as_placeholder():
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[:, :, 1] = 77

    assert is_virtual_camera_placeholder(frame)


def test_real_image_with_green_content_is_not_a_placeholder():
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    frame[:, :, 1] = np.arange(160, dtype=np.uint8)

    assert not is_virtual_camera_placeholder(frame)


def test_repeated_virtual_camera_slate_is_treated_as_unavailable():
    slate = np.zeros((18, 32), dtype=np.uint8)
    slate[4:8, 10:22] = 80

    assert virtual_stream_is_stalled((slate, slate.copy(), slate.copy()))
    changed = slate.copy()
    changed[0, 0] = 1
    assert not virtual_stream_is_stalled((slate, slate.copy(), changed))
