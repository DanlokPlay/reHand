import hashlib
import threading
from collections import deque
from types import SimpleNamespace

from rehand.hand.landmarker import AsyncHandLandmarker, DEFAULT_HAND_MODEL


def bare_adapter():
    adapter = object.__new__(AsyncHandLandmarker)
    adapter._external_callback = None
    adapter._lock = threading.RLock()
    adapter._latest = None
    adapter._pending = {}
    adapter._pending_order = deque()
    return adapter


def result(x=0.5, score=0.9):
    points = [SimpleNamespace(x=x, y=0.5, z=0.0) for _ in range(21)]
    category = SimpleNamespace(score=score, category_name="Right", display_name="")
    return SimpleNamespace(hand_landmarks=[points], handedness=[[category]])


def test_official_hand_landmarker_model_is_present_and_verified():
    digest = hashlib.sha256(DEFAULT_HAND_MODEL.read_bytes()).hexdigest()

    assert digest == "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"


def test_callback_preserves_source_timestamp_and_adapts_landmarks():
    adapter = bare_adapter()
    adapter._pending[1500] = 1.456
    adapter._pending_order.append(1500)

    adapter._on_result(result(), None, 1500)
    packet = adapter.latest()

    assert packet is not None
    assert packet.source_timestamp == 1.456
    assert packet.hands[0].confidence == 0.9
    assert len(packet.hands[0].landmarks.landmark) == 21
    assert packet.hands[0].handedness.classification[0].label == "Right"


def test_older_callback_cannot_replace_newer_result():
    adapter = bare_adapter()
    adapter._pending.update({1000: 1.0, 1100: 1.1})
    adapter._pending_order.extend((1000, 1100))
    adapter._on_result(result(x=0.6), None, 1100)
    adapter._on_result(result(x=0.2), None, 1000)

    assert adapter.latest().source_timestamp == 1.1
    assert adapter.latest().hands[0].landmarks.landmark[0].x == 0.6
