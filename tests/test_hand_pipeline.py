from collections import deque

import cv2
import numpy as np

from rehand.hand.controller import CommandType, HandController
from rehand.hand.cursor import AbsolutePalmMapper, ScreenRect
from rehand.hand.landmarker import LandmarkedHand, LandmarkPacket
from rehand.hand.pipeline import HandTrackingPipeline
from rehand.hand.session import TrackingState

from .helpers import Handedness, translated, v_hand


class FakeLandmarker:
    def __init__(self, packets=()):
        self.packets = deque(packets)

    def submit(self, _frame, _timestamp):
        return None

    def latest(self, after_timestamp=-1.0):
        if self.packets and self.packets[0].source_timestamp > after_timestamp:
            return self.packets.popleft()
        return None

    def close(self):
        return None


class ScheduledLandmarker(FakeLandmarker):
    def __init__(self, packets=()):
        super().__init__(packets)
        self.current_timestamp = -1.0

    def submit(self, _frame, timestamp):
        self.current_timestamp = timestamp

    def latest(self, after_timestamp=-1.0):
        if (
            self.packets
            and self.packets[0].source_timestamp <= self.current_timestamp
            and self.packets[0].source_timestamp > after_timestamp
        ):
            return self.packets.popleft()
        return None


def packet(timestamp, hand=None):
    hand = v_hand() if hand is None else hand
    marked = LandmarkedHand(hand, Handedness(), 0.95)
    return LandmarkPacket(timestamp, int(timestamp * 1000), (marked,))


def texture(seed=11):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (240, 320, 3), dtype=np.uint8)


def pipeline(packets):
    mapper = AbsolutePalmMapper(
        ScreenRect(0, 0, 1000, 500),
        inverse_x=False,
    )
    return HandTrackingPipeline(FakeLandmarker(packets), mapper, HandController())


def test_first_hand_position_seeds_corresponding_screen_point():
    frame = texture()
    tracking = pipeline([packet(1.0), packet(1.02)])

    tracking.process(frame, 1.0, current_cursor=(10, 10), now=1.0)
    output = tracking.process(frame, 1.02, current_cursor=(10, 10), now=1.02)

    assert output.session.state == TrackingState.TRACKED
    assert output.cursor_position is not None
    x, y = output.cursor_position
    assert 450 <= x <= 600
    assert 360 <= y <= 440


def test_optical_flow_moves_cursor_without_new_landmark_result():
    first = texture()
    shifted = cv2.warpAffine(first, np.float32([[1, 0, 8], [0, 1, 0]]), (320, 240))
    tracking = pipeline([packet(2.0), packet(2.02)])
    tracking.process(first, 2.0, current_cursor=(10, 10), now=2.0)
    seeded = tracking.process(first, 2.02, current_cursor=(10, 10), now=2.02)

    moved = tracking.process(shifted, 2.02 + 1 / 60, seeded.cursor_position, now=2.02 + 1 / 60)

    assert moved.flow_quality > 0.0
    assert moved.cursor_position is not None
    assert moved.cursor_position[0] > seeded.cursor_position[0]


def test_session_holds_then_releases_drag_once_after_350ms():
    frame = texture()
    tracking = pipeline([packet(3.0), packet(3.02)])
    tracking.process(frame, 3.0, current_cursor=(10, 10), now=3.0)
    first = tracking.process(frame, 3.02, current_cursor=(10, 10), now=3.02)
    tracking.controller.state.mouse_pressed = True
    tracking.controller.pinch_dragging = True
    tracking.controller.pinch_was_pressed = True

    hold = tracking.process(frame, 3.24, first.cursor_position, now=3.24)
    lost = tracking.process(frame, 3.28, first.cursor_position, now=3.28)
    repeated = tracking.process(frame, 3.50, first.cursor_position, now=3.50)

    assert hold.session.state == TrackingState.HOLD
    assert not any(command.type == CommandType.LEFT_UP for command in hold.commands)
    assert [command.type for command in lost.commands] == [CommandType.LEFT_UP]
    assert not any(command.type == CommandType.LEFT_UP for command in repeated.commands)


def test_clipped_fingertips_warn_but_keep_cursor_tracking():
    hand = v_hand()
    hand.landmark[8].x = 0.01
    frame = texture()
    tracking = pipeline([packet(4.0, hand), packet(4.02, hand)])

    tracking.process(frame, 4.0, current_cursor=(10, 10), now=4.0)
    output = tracking.process(frame, 4.02, current_cursor=(10, 10), now=4.02)

    assert output.session.state == TrackingState.TRACKED
    assert output.cursor_position is not None
    assert tracking.controller.state.gesture_warning
    assert not tracking.controller.state.edge_warning


def test_cursor_updates_at_camera_rate_while_landmarks_arrive_at_20fps():
    base = texture()
    neutral_hand = v_hand()
    neutral_hand.landmark[16].y = 0.20
    packets = [
        packet(
            5.0 + frame_index / 60.0,
            translated(neutral_hand, frame_index / 320.0),
        )
        for frame_index in range(0, 61, 3)
    ]
    mapper = AbsolutePalmMapper(
        ScreenRect(0, 0, 1920, 1080),
        inverse_x=False,
    )
    tracking = HandTrackingPipeline(ScheduledLandmarker(packets), mapper)
    current = (0, 0)
    cursor_updates = 0
    latest = None
    for frame_index in range(61):
        timestamp = 5.0 + frame_index / 60.0
        frame = cv2.warpAffine(
            base,
            np.float32([[1, 0, frame_index], [0, 1, 0]]),
            (320, 240),
        )
        latest = tracking.process(frame, timestamp, current_cursor=current, now=timestamp)
        if latest.cursor_position is not None:
            current = latest.cursor_position
            cursor_updates += 1

    assert cursor_updates >= 55
    assert latest is not None
    assert 58.0 <= latest.metrics.camera_fps <= 62.0
    assert 58.0 <= latest.metrics.cursor_fps <= 62.0
    assert 18.0 <= latest.metrics.landmark_fps <= 22.0
