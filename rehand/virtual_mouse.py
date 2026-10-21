import threading

from .hand.cursor import ScreenRect


class VirtualMouse:
    """An isolated input sink; it never calls an operating-system input API."""

    def __init__(self, screen: ScreenRect):
        self._lock = threading.RLock()
        self._position = (screen.left + screen.width // 2, screen.top + screen.height // 2)
        self.left_pressed = False
        self.scroll_steps = 0.0

    def position(self):
        with self._lock:
            return self._position

    def move_to(self, x, y):
        with self._lock:
            self._position = (int(x), int(y))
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

    def scroll(self, steps):
        self.scroll_steps += steps
        return True

    def release_all(self):
        return self.left_up()
