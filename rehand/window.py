from __future__ import annotations

import cv2
import win32gui


def find_window_handle(title: str) -> int:
    direct = win32gui.FindWindow(None, title)
    if direct:
        return direct
    matches: list[int] = []

    def collect(hwnd, _):
        if win32gui.IsWindowVisible(hwnd) and title in win32gui.GetWindowText(hwnd):
            matches.append(hwnd)
        return True

    try:
        win32gui.EnumWindows(collect, None)
    except Exception:
        return 0
    return matches[0] if matches else 0


class WindowController:
    def __init__(self, title: str, width: int, height: int) -> None:
        self.title = title
        self.width = width
        self.height = height
        self.fullscreen = False

    def create(self) -> None:
        cv2.namedWindow(self.title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.title, self.width, self.height)

    def show(self, frame) -> None:
        cv2.imshow(self.title, frame)

    def is_minimized(self) -> bool:
        hwnd = find_window_handle(self.title)
        return bool(hwnd and win32gui.IsIconic(hwnd))

    def is_closed(self) -> bool:
        hwnd = find_window_handle(self.title)
        if hwnd:
            return False
        try:
            return cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) < 1
        except Exception:
            return False

    def toggle_fullscreen(self) -> bool:
        self.fullscreen = not self.fullscreen
        mode = cv2.WINDOW_FULLSCREEN if self.fullscreen else cv2.WINDOW_NORMAL
        cv2.setWindowProperty(self.title, cv2.WND_PROP_FULLSCREEN, mode)
        return self.fullscreen

    def close(self) -> None:
        try:
            cv2.destroyWindow(self.title)
        except Exception:
            pass
