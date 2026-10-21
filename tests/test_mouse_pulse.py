import win32con
import threading
from rehand.mouse import MouseController


class Timer:
    def __init__(self, delay, callback):
        self.delay, self.callback = delay, callback
        self.started = self.canceled = False
    def start(self): self.started = True
    def cancel(self): self.canceled = True
    def fire(self): self.callback()


def mouse(monkeypatch):
    events, timers = [], []
    def timer(delay, callback):
        value = Timer(delay, callback)
        timers.append(value)
        return value
    monkeypatch.setattr('rehand.mouse.send_input_mouse', lambda flags, **kwargs: events.append(flags) or True)
    value = MouseController(timer_factory=timer)
    value.position = lambda: (300, 400)
    return value, events, timers


def test_click_has_a_nonblocking_press_visible_to_frame_polling_apps(monkeypatch):
    value, events, timers = mouse(monkeypatch)
    assert value.click()
    assert value.left_pressed and events == [win32con.MOUSEEVENTF_LEFTDOWN]
    assert timers[0].started and timers[0].delay == .025
    value.move_to(600, 700)
    assert len(events) == 1
    timers[0].fire()
    assert not value.left_pressed and events[-1] == win32con.MOUSEEVENTF_LEFTUP
    value.move_to(600, 700)
    assert events[-1] == 0


def test_previous_click_timer_cannot_release_a_new_drag(monkeypatch):
    value, events, timers = mouse(monkeypatch)
    value.click()
    value.left_down()
    assert timers[0].canceled and value.left_pressed
    before = list(events)
    timers[0].fire()
    assert events == before and value.left_pressed
    value.release_all()
    assert not value.left_pressed


def test_repeated_clicks_are_distinct_and_cleanup_revokes_timers(monkeypatch):
    value, events, timers = mouse(monkeypatch)
    value.click()
    value.click()
    assert events == [win32con.MOUSEEVENTF_LEFTDOWN, win32con.MOUSEEVENTF_LEFTUP, win32con.MOUSEEVENTF_LEFTDOWN]
    timers[0].fire()
    assert value.left_pressed
    value.release_all()
    before = list(events)
    timers[1].fire()
    assert events == before and not value.left_pressed


def test_real_timer_releases_the_button_without_another_camera_frame(monkeypatch):
    released = threading.Event()
    def send(flags, **kwargs):
        if flags == win32con.MOUSEEVENTF_LEFTUP:
            released.set()
        return True
    monkeypatch.setattr('rehand.mouse.send_input_mouse', send)
    value = MouseController()
    value.position = lambda: (300, 400)
    try:
        assert value.click()
        assert released.wait(1)
        with value._lock:
            assert not value.left_pressed
    finally:
        value.release_all()


def test_failed_async_release_pauses_input_and_reports_the_error(monkeypatch):
    from .test_pinch_pointer import system
    result = system()
    value, events, timers = mouse(monkeypatch)
    result[4].mouse = value
    value.click()
    monkeypatch.setattr('rehand.mouse.send_input_mouse', lambda *args, **kwargs: False)
    timers[0].fire()
    assert value.error and value.left_pressed
    try:
        result[4].poll()
        assert not result[4].active and result[4].error
        assert not result[2].controller.state.enabled
    finally:
        monkeypatch.setattr('rehand.mouse.send_input_mouse', lambda *args, **kwargs: True)
        result[4].close()
        result[2].close()
