from types import SimpleNamespace

import numpy as np

from rehand import app
from rehand.state import CameraStatus, StartupStage

from .helpers import Handedness, v_hand


def test_primary_monitor_is_selected_independently_from_camera_profile():
    secondary = SimpleNamespace(x=1920, y=0, width=1280, height=720, is_primary=False)
    primary = SimpleNamespace(x=0, y=0, width=1920, height=1080, is_primary=True)

    assert app.select_primary_monitor([secondary, primary]) is primary


class FakeWindow:
    last_instance = None

    def __init__(self, *_args):
        self.frames_shown = 0
        FakeWindow.last_instance = self

    def create(self):
        pass

    def show(self, frame):
        assert frame.shape == (720, 1280, 3)
        self.frames_shown += 1

    def is_closed(self):
        return self.frames_shown >= 1

    def is_minimized(self):
        return False

    def toggle_fullscreen(self):
        return False

    def close(self):
        pass


class FakeMouse:
    def __init__(self):
        self.left_pressed = False
        self.moves = []

    def position(self):
        return 500, 400

    def move_to(self, x, y):
        self.moves.append((x, y))
        return True

    def left_down(self):
        self.left_pressed = True
        return True

    def left_up(self):
        self.left_pressed = False
        return True

    def click(self):
        return True

    def double_click(self):
        return True

    def scroll(self, _amount):
        return True

    def release_all(self):
        self.left_pressed = False


class FakeCamera:
    def __init__(self):
        self.status = CameraStatus(
            stage=StartupStage.READY,
            ready=True,
            width=1280,
            height=720,
            fps=30.0,
        )

    def read(self):
        return True, np.zeros((720, 1280, 3), dtype=np.uint8)

    def close(self):
        pass


class FakeModel:
    def process(self, _frame):
        return SimpleNamespace(
            multi_hand_landmarks=[v_hand()],
            multi_handedness=[Handedness()],
            multi_face_landmarks=None,
        )

    def close(self):
        pass


def test_hand_mode_runs_one_frame_without_hardware(monkeypatch):
    fake_camera = FakeCamera()
    fake_models = (FakeModel(), SimpleNamespace(), FakeModel(), FakeModel(), SimpleNamespace())
    monkeypatch.setattr(app, "WindowController", FakeWindow)
    monkeypatch.setattr(app, "MouseController", FakeMouse)
    monkeypatch.setattr(app, "_wait_for_startup", lambda: fake_models)
    monkeypatch.setattr(app, "camera_service", fake_camera)
    monkeypatch.setattr(
        app,
        "get_monitors",
        lambda: [SimpleNamespace(x=0, y=0, width=1920, height=1080)],
    )
    monkeypatch.setattr(app.cv2, "setMouseCallback", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(app.cv2, "waitKey", lambda *_args, **_kwargs: -1)
    monkeypatch.setattr(app.cv2, "destroyAllWindows", lambda: None)

    original_wait = app._wait_for_startup

    def startup():
        app.camera_service = fake_camera
        return original_wait()

    monkeypatch.setattr(app, "_wait_for_startup", startup)
    assert app.run() == 0
    assert FakeWindow.last_instance.frames_shown == 1
