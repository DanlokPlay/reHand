from __future__ import annotations

import ctypes
import time
from ctypes import wintypes

import win32api
import win32con


ULONG_PTR = wintypes.WPARAM
INPUT_MOUSE = 0
MOUSEEVENTF_VIRTUALDESK = 0x4000
user32 = ctypes.windll.user32


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class INPUT_UNION(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT)]


class INPUT(ctypes.Structure):
    _anonymous_ = ("union",)
    _fields_ = [("type", wintypes.DWORD), ("union", INPUT_UNION)]


def virtual_screen_rect() -> tuple[int, int, int, int]:
    return (
        user32.GetSystemMetrics(76),
        user32.GetSystemMetrics(77),
        user32.GetSystemMetrics(78),
        user32.GetSystemMetrics(79),
    )


def normalized_absolute_coordinates(x: int, y: int) -> tuple[int, int]:
    left, top, width, height = virtual_screen_rect()
    width = max(1, width - 1)
    height = max(1, height - 1)
    normalized_x = int(round((x - left) * 65535 / width))
    normalized_y = int(round((y - top) * 65535 / height))
    return max(0, min(65535, normalized_x)), max(0, min(65535, normalized_y))


def send_input_mouse(flags: int, x: int | None = None, y: int | None = None, data: int = 0) -> bool:
    dx = dy = 0
    effective_flags = flags
    if x is not None and y is not None:
        dx, dy = normalized_absolute_coordinates(x, y)
        effective_flags |= win32con.MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK
        if flags == 0:
            effective_flags |= win32con.MOUSEEVENTF_MOVE
    event = INPUT(
        type=INPUT_MOUSE,
        mi=MOUSEINPUT(
            dx=dx,
            dy=dy,
            mouseData=int(data),
            dwFlags=effective_flags,
            time=0,
            dwExtraInfo=0,
        ),
    )
    return user32.SendInput(1, ctypes.byref(event), ctypes.sizeof(INPUT)) == 1


class MouseController:
    """Owns mouse button state so cleanup can always be performed safely."""

    def __init__(self) -> None:
        self.left_pressed = False

    def position(self) -> tuple[int, int]:
        point = win32api.GetCursorPos()
        return int(point[0]), int(point[1])

    def move_to(self, x: int, y: int) -> bool:
        return send_input_mouse(0, x=x, y=y)

    def left_down(self) -> bool:
        if self.left_pressed:
            return True
        x, y = self.position()
        if send_input_mouse(win32con.MOUSEEVENTF_LEFTDOWN, x=x, y=y):
            self.left_pressed = True
            return True
        return False

    def left_up(self) -> bool:
        if not self.left_pressed:
            return True
        x, y = self.position()
        if send_input_mouse(win32con.MOUSEEVENTF_LEFTUP, x=x, y=y):
            self.left_pressed = False
            return True
        return False

    def click(self) -> bool:
        if not self.left_down():
            return False
        return self.left_up()

    def double_click(self, interval: float = 0.02) -> bool:
        if not self.click():
            return False
        time.sleep(interval)
        return self.click()

    def scroll(self, steps: int) -> bool:
        if steps == 0:
            return False
        x, y = self.position()
        return send_input_mouse(
            win32con.MOUSEEVENTF_WHEEL,
            x=x,
            y=y,
            data=int(steps * win32con.WHEEL_DELTA),
        )

    def release_all(self) -> None:
        try:
            self.left_up()
        finally:
            self.left_pressed = False
