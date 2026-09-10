import threading

import numpy as np

from rehand.camera import LatestFrameBuffer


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
