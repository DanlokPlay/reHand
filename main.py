import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import ctypes
from screeninfo import get_monitors
import time
import json
from datetime import datetime
import math
from collections import deque
import os
import tkinter as tk
from tkinter import ttk
import threading
import queue
import win32gui
import win32con
import win32api
from ctypes import wintypes

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0
pyautogui.MINIMUM_DURATION = 0
MOVE_INTERVAL = 0.033
MOVEMENT_THRESHOLD = 3
WINDOW_NAME = "Unified Gesture Control"
TARGET_WIDTH = 1280
TARGET_HEIGHT = 720
FULLSCREEN_MODE = False
NOSE_TIP = 1
NOSE_BRIDGE = 168
LEFT_EYEBROW_INNER = 105
LEFT_EYEBROW_OUTER = 70
RIGHT_EYEBROW_INNER = 334
RIGHT_EYEBROW_OUTER = 300
CHIN = 152
JAW_LEFT = 234
JAW_RIGHT = 454
FOREHEAD_CENTER = 10
LEFT_EYE_CENTER = 468
RIGHT_EYE_CENTER = 473
floating_gaze_indicator = None
floating_gaze_enabled = False
floating_heatmap_enabled = False


def configure_camera_to_max_resolution(cap):
    if cap is None or not cap.isOpened():
        return 0, 0
    candidate_modes = [
        (3840, 2160),
        (2560, 1440),
        (1920, 1080),
        (1600, 900),
        (1280, 720),
        (1024, 768),
        (800, 600),
        (640, 480),
    ]
    best_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 0
    best_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 0
    best_pixels = best_width * best_height
    try:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    except Exception:
        pass
    for req_width, req_height in candidate_modes:
        try:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, req_width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, req_height)
            time.sleep(0.05)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            actual_height, actual_width = frame.shape[:2]
            actual_pixels = actual_width * actual_height
            if actual_pixels > best_pixels:
                best_width, best_height = actual_width, actual_height
                best_pixels = actual_pixels
        except Exception:
            continue
    if best_width > 0 and best_height > 0:
        try:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, best_width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, best_height)
        except Exception:
            pass
    return best_width, best_height


cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Cannot open camera")
    exit(1)
camera_frame_width, camera_frame_height = configure_camera_to_max_resolution(cap)
print(f"Camera initialized at: {camera_frame_width}x{camera_frame_height}")


def toggle_fullscreen_window(window_name=WINDOW_NAME):
    try:
        current_prop = cv2.getWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN)
        if current_prop == cv2.WINDOW_FULLSCREEN:
            cv2.setWindowProperty(
                window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL
            )
            print("Fullscreen mode: OFF")
            return False
        else:
            cv2.setWindowProperty(
                window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN
            )
            print("Fullscreen mode: ON")
            return True
    except Exception as e:
        print(f"Error toggling fullscreen: {e}")
        return False


def initialize_mediapipe():
    hands = mp.solutions.hands.Hands(
        max_num_hands=2,
        model_complexity=1,
        min_detection_confidence=0.58,
        min_tracking_confidence=0.50,
    )
    draw = mp.solutions.drawing_utils
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.3,
    )
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return hands, draw, face_mesh, pose, mp_pose


def resize_image(image, target_width, target_height):
    h, w = image.shape[:2]
    aspect_ratio = w / h
    target_aspect_ratio = target_width / target_height
    if aspect_ratio > target_aspect_ratio:
        new_width = target_width
        new_height = int(target_width / aspect_ratio)
    else:
        new_height = target_height
        new_width = int(target_height * aspect_ratio)
    resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
    result = np.zeros((target_height, target_width, 3), dtype=np.uint8)
    y_offset = (target_height - new_height) // 2
    x_offset = (target_width - new_width) // 2
    result[y_offset : y_offset + new_height, x_offset : x_offset + new_width] = resized
    return result


def safe_screen_coordinates(x, y, screen_width, screen_height, safe_margin=50):
    x_safe = max(safe_margin, min(screen_width - safe_margin, x))
    y_safe = max(safe_margin, min(screen_height - safe_margin, y))
    return x_safe, y_safe


HAND_INPUT_BACKEND = "sendinput"
ULONG_PTR = wintypes.WPARAM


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


INPUT_MOUSE = 0
MOUSEEVENTF_VIRTUALDESK = 0x4000
user32 = ctypes.windll.user32


def get_virtual_screen_rect():
    left = win32api.GetSystemMetrics(win32con.SM_XVIRTUALSCREEN)
    top = win32api.GetSystemMetrics(win32con.SM_YVIRTUALSCREEN)
    width = win32api.GetSystemMetrics(win32con.SM_CXVIRTUALSCREEN)
    height = win32api.GetSystemMetrics(win32con.SM_CYVIRTUALSCREEN)
    return left, top, max(1, width), max(1, height)


def normalize_absolute_coordinates(x, y):
    left, top, width, height = get_virtual_screen_rect()
    clamped_x = clamp(x, left, left + width - 1)
    clamped_y = clamp(y, top, top + height - 1)
    norm_x = int(round((clamped_x - left) * 65535 / max(1, width - 1)))
    norm_y = int(round((clamped_y - top) * 65535 / max(1, height - 1)))
    return norm_x, norm_y


def send_input_mouse(flags, x=None, y=None, data=0):
    try:
        dx = 0
        dy = 0
        if x is not None and y is not None:
            dx, dy = normalize_absolute_coordinates(int(x), int(y))
            flags |= win32con.MOUSEEVENTF_MOVE | win32con.MOUSEEVENTF_ABSOLUTE
            flags |= MOUSEEVENTF_VIRTUALDESK
        mouse_input = MOUSEINPUT(
            dx=dx,
            dy=dy,
            mouseData=int(data),
            dwFlags=flags,
            time=0,
            dwExtraInfo=0,
        )
        input_event = INPUT(type=INPUT_MOUSE, mi=mouse_input)
        sent = user32.SendInput(1, ctypes.byref(input_event), ctypes.sizeof(INPUT))
        return sent == 1
    except Exception:
        return False


def send_mouse_event(flags, data=0, x=None, y=None):
    try:
        if HAND_INPUT_BACKEND == "sendinput":
            return send_input_mouse(flags, x=x, y=y, data=data)
        if x is not None and y is not None:
            win32api.SetCursorPos((int(x), int(y)))
        win32api.mouse_event(flags, 0, 0, data, 0)
        return True
    except Exception:
        return False


def get_system_cursor_pos():
    try:
        return win32api.GetCursorPos()
    except Exception:
        return pyautogui.position()


def left_button_down():
    x, y = get_system_cursor_pos()
    return send_mouse_event(win32con.MOUSEEVENTF_LEFTDOWN, x=x, y=y)


def left_button_up():
    x, y = get_system_cursor_pos()
    return send_mouse_event(win32con.MOUSEEVENTF_LEFTUP, x=x, y=y)


def left_button_click():
    return left_button_down() and left_button_up()


def left_button_double_click(interval=0.02):
    if not left_button_click():
        return False
    time.sleep(interval)
    return left_button_click()


def vertical_scroll(steps):
    wheel_delta = int(steps * 120)
    if wheel_delta == 0:
        return False
    x, y = get_system_cursor_pos()
    return send_mouse_event(win32con.MOUSEEVENTF_WHEEL, wheel_delta, x=x, y=y)


def hand_move_pointer(x, y):
    if HAND_INPUT_BACKEND == "sendinput":
        return send_mouse_event(0, x=int(x), y=int(y))
    try:
        win32api.SetCursorPos((int(x), int(y)))
        return True
    except Exception:
        return False


def optimized_move(x, y, last_move_time, prev_x, prev_y):
    """Улучшенное движение курсора с плавным сглаживанием."""
    global hand_cursor_smooth_x, hand_cursor_smooth_y

    current_time = time.time()
    move_interval = globals().get("HAND_MOVE_INTERVAL", MOVE_INTERVAL)
    if current_time - last_move_time < move_interval:
        return prev_x, prev_y, last_move_time

    if hand_cursor_smooth_x is None or hand_cursor_smooth_y is None:
        hand_cursor_smooth_x = float(prev_x)
        hand_cursor_smooth_y = float(prev_y)

    dx = x - hand_cursor_smooth_x
    dy = y - hand_cursor_smooth_y
    distance = math.hypot(dx, dy)

    deadzone = globals().get("HAND_CURSOR_DEADZONE_PIXELS", MOVEMENT_THRESHOLD)
    if distance < deadzone:
        return prev_x, prev_y, last_move_time

    min_alpha = globals().get("HAND_SMOOTHING_MIN_ALPHA", 0.35)
    max_alpha = globals().get("HAND_SMOOTHING_MAX_ALPHA", 0.75)
    fast_distance = globals().get("HAND_FAST_DISTANCE_PIXELS", 250)
    alpha = min_alpha + (max_alpha - min_alpha) * min(1.0, distance / fast_distance)

    hand_cursor_smooth_x += dx * alpha
    hand_cursor_smooth_y += dy * alpha
    move_x = int(round(hand_cursor_smooth_x))
    move_y = int(round(hand_cursor_smooth_y))

    if move_x == prev_x and move_y == prev_y:
        return prev_x, prev_y, last_move_time

    try:
        if hand_move_pointer(move_x, move_y):
            return move_x, move_y, current_time
        return prev_x, prev_y, current_time
    except pyautogui.FailSafeException:
        safe_x, safe_y = safe_screen_coordinates(prev_x, prev_y,
                                                 get_monitors()[0].width,
                                                 get_monitors()[0].height)
        hand_move_pointer(safe_x, safe_y)
        hand_cursor_smooth_x = float(safe_x)
        hand_cursor_smooth_y = float(safe_y)
        return safe_x, safe_y, current_time
    except Exception:
        return prev_x, prev_y, current_time


def save_json_data(filename, data):
    try:
        with open(filename, "w") as f:
            json.dump(data, f, indent=2)
        print(f"Data saved to {filename}")
        return True
    except Exception as e:
        print(f"Error saving data: {e}")
        return False


def load_json_data(filename):
    try:
        with open(filename, "r") as f:
            data = json.load(f)
        print(f"Data loaded from {filename}")
        return data
    except Exception as e:
        print(f"Error loading data: {e}")
        return None


def draw_text(image, text, position, color=(255, 255, 255), scale=0.7, thickness=2):
    cv2.putText(
        image,
        text,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )
    return image


def draw_rectangle(image, top_left, bottom_right, color=(255, 255, 255), thickness=2):
    cv2.rectangle(image, top_left, bottom_right, color, thickness)
    return image


def find_window_handle_by_title(title):
    hwnds = []

    def enum_proc(hwnd, _):
        try:
            if win32gui.IsWindowVisible(hwnd):
                window_text = win32gui.GetWindowText(hwnd)
                if window_text and title in window_text:
                    hwnds.append(hwnd)
        except Exception:
            pass
        return True

    try:
        win32gui.EnumWindows(enum_proc, None)
    except Exception:
        pass
    return hwnds[0] if hwnds else 0


def get_control_window_handle():
    try:
        hwnd = win32gui.FindWindow(None, WINDOW_NAME)
        if hwnd:
            return hwnd
        return find_window_handle_by_title(WINDOW_NAME)
    except Exception:
        return 0


def is_control_window_minimized():
    hwnd = get_control_window_handle()
    if hwnd:
        try:
            return bool(win32gui.IsIconic(hwnd))
        except Exception:
            return False
    try:
        return cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1
    except Exception:
        return False


def is_control_window_closed():
    hwnd = get_control_window_handle()
    if hwnd:
        return False
    try:
        visible = cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE)
        return visible < 1
    except Exception:
        # If we cannot query the window, do not assume it is closed immediately.
        return False


class ControlState:
    def __init__(self, mode="hand"):
        self.mode = mode
        self.panel_visible = True
        self.mouse_pressed = False
        self.last_move_time = 0
        self.prev_x, self.prev_y = pyautogui.position()
        self.fullscreen_window = False

    def toggle_panel(self):
        self.panel_visible = not self.panel_visible
        print(f"Control panel {'visible' if self.panel_visible else 'hidden'}")

    def toggle_fullscreen_window(self, window_name="Gesture Control"):
        self.fullscreen_window = toggle_fullscreen_window(window_name)

    def reset_cursor_state(self):
        if self.mouse_pressed:
            if left_button_up():
                self.mouse_pressed = False


# =========================
# GUI LAYER
# =========================
class ControlPanel:
    def __init__(self, mode_name, mode_color):
        self.panel_width = 200
        self.panel_height = 220
        self.key_size = 40
        self.key_margin = 5
        self.mode_name = mode_name
        self.mode_color = mode_color
        self.buttons = {}
        self.active_buttons = {}
        self.show_button_rect = None

    def update_buttons(self):
        pass

    def _layout_grid_size(self):
        if not self.active_buttons:
            return 1, 1
        max_col = 0
        max_row = 0
        for btn_data in self.active_buttons.values():
            col = btn_data.get("col", 0)
            row = btn_data.get("row", 0)
            colspan = max(1, btn_data.get("colspan", 1))
            max_col = max(max_col, col + colspan)
            max_row = max(max_row, row + 1)
        return max_col, max_row

    def draw(self, image, panel_visible=True, scale_factor=1.0):
        h, w = image.shape[:2]
        self.update_buttons()
        cols, rows = self._layout_grid_size()
        panel_margin_base = 10
        header_height_base = 30
        inner_padding_base = 10
        available_w = max(1, w - panel_margin_base * 2)
        available_h = max(1, h - panel_margin_base * 2)
        base_panel_width = max(
            self.panel_width,
            inner_padding_base * 2
            + cols * self.key_size
            + max(0, cols - 1) * self.key_margin,
        )
        base_panel_height = max(
            self.panel_height,
            header_height_base
            + inner_padding_base
            + rows * self.key_size
            + max(0, rows - 1) * self.key_margin
            + 10,
        )
        fit_scale = min(
            available_w / base_panel_width, available_h / base_panel_height, 1.0
        )
        scale_factor = max(0.55, min(scale_factor, fit_scale))
        scaled_panel_width = int(self.panel_width * scale_factor)
        scaled_panel_height = int(self.panel_height * scale_factor)
        scaled_key_size = max(18, int(self.key_size * scale_factor))
        scaled_key_margin = max(2, int(self.key_margin * scale_factor))
        scaled_padding = max(6, int(inner_padding_base * scale_factor))
        scaled_header_height = max(24, int(header_height_base * scale_factor))
        scaled_font_scale = 0.7 * scale_factor
        if not panel_visible:
            small_btn_x = int(10 * scale_factor)
            small_btn_y = h - int(50 * scale_factor)
            small_btn_width = int(60 * scale_factor)
            small_btn_height = int(40 * scale_factor)
            cv2.rectangle(
                image,
                (small_btn_x, small_btn_y),
                (small_btn_x + small_btn_width, small_btn_y + small_btn_height),
                (50, 150, 200),
                -1,
            )
            cv2.rectangle(
                image,
                (small_btn_x, small_btn_y),
                (small_btn_x + small_btn_width, small_btn_y + small_btn_height),
                (255, 255, 255),
                1,
            )
            cv2.putText(
                image,
                "Show",
                (
                    small_btn_x + int(10 * scale_factor),
                    small_btn_y + int(25 * scale_factor),
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                scaled_font_scale * 0.7,
                (255, 255, 255),
                1,
            )
            self.show_button_rect = (
                small_btn_x,
                small_btn_y,
                small_btn_width,
                small_btn_height,
            )
            return image
        scaled_panel_width = max(
            scaled_panel_width,
            scaled_padding * 2
            + cols * scaled_key_size
            + max(0, cols - 1) * scaled_key_margin,
        )
        scaled_panel_height = max(
            scaled_panel_height,
            scaled_header_height
            + scaled_padding
            + rows * scaled_key_size
            + max(0, rows - 1) * scaled_key_margin
            + scaled_padding,
        )
        panel_x = min(
            max(8, int(10 * scale_factor)), max(0, w - scaled_panel_width - 4)
        )
        panel_y = min(
            max(8, h - scaled_panel_height - int(10 * scale_factor)),
            max(0, h - scaled_panel_height - 4),
        )
        overlay = image.copy()
        cv2.rectangle(
            overlay,
            (panel_x, panel_y),
            (panel_x + scaled_panel_width, panel_y + scaled_panel_height),
            (30, 30, 30),
            -1,
        )
        cv2.addWeighted(overlay, 0.7, image, 0.3, 0, image)
        cv2.rectangle(
            image,
            (panel_x, panel_y),
            (panel_x + scaled_panel_width, panel_y + scaled_panel_height),
            self.mode_color,
            2,
        )
        cv2.putText(
            image,
            f"MODE: {self.mode_name.upper()}",
            (panel_x + scaled_padding, panel_y + int(scaled_header_height * 0.7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            scaled_font_scale * 0.8,
            self.mode_color,
            1,
        )
        for key_name, btn_data in self.active_buttons.items():
            row = btn_data.get("row", 0)
            col = btn_data.get("col", 0)
            colspan = btn_data.get("colspan", 1)
            x = panel_x + scaled_padding + col * (scaled_key_size + scaled_key_margin)
            y = (
                panel_y
                + scaled_header_height
                + row * (scaled_key_size + scaled_key_margin)
            )
            width = scaled_key_size * colspan + scaled_key_margin * (colspan - 1)
            btn_data["x"] = x
            btn_data["y"] = y
            btn_data["width"] = width
            btn_data["height"] = scaled_key_size
            color = self.get_button_color(key_name, btn_data)
            cv2.rectangle(image, (x, y), (x + width, y + scaled_key_size), color, -1)
            cv2.rectangle(
                image, (x, y), (x + width, y + scaled_key_size), (255, 255, 255), 1
            )
            button_text = btn_data.get("label", key_name)
            font_scale = min(0.55 * scale_factor, 0.6)
            while font_scale > 0.25:
                text_size = cv2.getTextSize(
                    button_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1
                )[0]
                if text_size[0] <= width - 8:
                    break
                font_scale -= 0.05
            text_size = cv2.getTextSize(
                button_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1
            )[0]
            text_x = x + (width - text_size[0]) // 2
            text_y = y + (scaled_key_size + text_size[1]) // 2
            brightness = 0.299 * color[2] + 0.587 * color[1] + 0.114 * color[0]
            text_color = (0, 0, 0) if brightness > 150 else (255, 255, 255)
            outline_color = (255, 255, 255) if text_color == (0, 0, 0) else (0, 0, 0)
            cv2.putText(
                image,
                button_text,
                (text_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                outline_color,
                2,
            )
            cv2.putText(
                image,
                button_text,
                (text_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                text_color,
                1,
            )
        return image

    def get_button_color(self, key_name, btn_data):
        if key_name == "ESC":
            return (80, 80, 200)
        elif key_name == "H":
            return (100, 100, 100)
        elif key_name == "SHOW":
            return (50, 150, 200)
        elif key_name == "FULL":
            return (200, 150, 50)
        else:
            return self.mode_color

    def get_button_at_position(self, x, y, panel_visible=True):
        if not panel_visible:
            if self.show_button_rect:
                btn_x, btn_y, btn_width, btn_height = self.show_button_rect
                if btn_x <= x <= btn_x + btn_width and btn_y <= y <= btn_y + btn_height:
                    return "SHOW", {"key": "SHOW", "label": "Show Panel"}
            return None, None
        for key_name, btn_data in self.active_buttons.items():
            if "x" in btn_data and "y" in btn_data:
                btn_x = btn_data["x"]
                btn_y = btn_data["y"]
                btn_width = btn_data["width"]
                btn_height = btn_data["height"]
                if btn_x <= x <= btn_x + btn_width and btn_y <= y <= btn_y + btn_height:
                    return key_name, btn_data
        return None, None


class FloatingGazeIndicator:
    def __init__(self, screen_width, screen_height):
        self.screen_width = screen_width
        self.screen_height = screen_height
        self.root = None
        self.canvas = None
        self.is_running = False
        self.x = screen_width // 2
        self.y = screen_height // 2
        self.update_queue = queue.Queue()
        self.indicator_size = 40
        self.heatmap_enabled = False
        self.heatmap_data = None
        self.grid_cols = 5
        self.grid_rows = 6
        self.last_update_time = 0
        self.update_interval = 0.1
        self.heatmap_colors = [
            "#0000FF",
            "#0044FF",
            "#0088FF",
            "#00CCFF",
            "#00FFCC",
            "#00FF88",
            "#00FF44",
            "#00FF00",
            "#44FF00",
            "#88FF00",
            "#CCFF00",
            "#FFFF00",
            "#FFCC00",
            "#FF8800",
            "#FF4400",
            "#FF0000",
        ]

    def start(self):
        if self.is_running:
            return
        self.is_running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        self.root = tk.Tk()
        self.root.title("Gaze Tracker - Heatmap")
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        try:
            self.root.attributes("-alpha", 0.7)
            self.root.attributes("-transparentcolor", "black")
        except:
            pass
        self.root.geometry(f"{self.screen_width}x{self.screen_height}+0+0")
        print(f"Static heatmap window: {self.screen_width}x{self.screen_height}")
        self.canvas = tk.Canvas(
            self.root,
            width=self.screen_width,
            height=self.screen_height,
            bg="black",
            highlightthickness=0,
        )
        self.canvas.pack()
        self._draw_heatmap_grid()
        self._draw_indicator()
        self._process_queue()
        self.root.mainloop()

    def start_heatmap(self, grid_cols=5, grid_rows=6):
        self.heatmap_enabled = True
        self.grid_cols = grid_cols
        self.grid_rows = grid_rows
        self.heatmap_data = [0.0] * (grid_cols * grid_rows)
        self.last_update_time = time.time()
        print(f"Heatmap recording started: {grid_cols}x{grid_rows}")

    def stop_heatmap(self):
        self.heatmap_enabled = False
        self.heatmap_data = None
        print("Heatmap recording stopped")
        self._draw_heatmap_grid()
        self._draw_indicator()

    def update_position(self, x, y):
        self.x = x
        self.y = y
        if self.heatmap_enabled and self.heatmap_data is not None:
            current_time = time.time()
            if current_time - self.last_update_time >= self.update_interval:
                self.last_update_time = current_time
                col = int(x / self.screen_width * self.grid_cols)
                row = int(y / self.screen_height * self.grid_rows)
                col = max(0, min(col, self.grid_cols - 1))
                row = max(0, min(row, self.grid_rows - 1))
                idx = row * self.grid_cols + col
                self.heatmap_data[idx] += self.update_interval
        if self.root:
            self.update_queue.put("update")

    def _draw_heatmap_grid(self):
        if not self.canvas:
            return
        self.canvas.delete("heatmap")
        cell_w = self.screen_width / self.grid_cols
        cell_h = self.screen_height / self.grid_rows
        for row in range(self.grid_rows):
            for col in range(self.grid_cols):
                x1 = col * cell_w
                y1 = row * cell_h
                x2 = (col + 1) * cell_w
                y2 = (row + 1) * cell_h
                if self.heatmap_enabled and self.heatmap_data is not None:
                    idx = row * self.grid_cols + col
                    time_val = self.heatmap_data[idx]
                    if time_val > 0:
                        max_time = max(self.heatmap_data) if self.heatmap_data else 1.0
                        norm = min(1.0, time_val / max_time) if max_time > 0 else 0
                        color_idx = min(
                            int(norm * (len(self.heatmap_colors) - 1)),
                            len(self.heatmap_colors) - 1,
                        )
                        color = self.heatmap_colors[color_idx]
                        self.canvas.create_rectangle(
                            x1,
                            y1,
                            x2,
                            y2,
                            fill=color,
                            outline="#555",
                            width=1,
                            tags="heatmap",
                        )
                        if time_val > 0.5:
                            self.canvas.create_text(
                                (x1 + x2) / 2,
                                (y1 + y2) / 2,
                                text=f"{time_val:.1f}s",
                                fill="black",
                                font=("Arial", 9, "bold"),
                                tags="heatmap",
                            )
                        continue
                self.canvas.create_rectangle(
                    x1, y1, x2, y2, fill="", outline="#333", width=1, tags="heatmap"
                )

    def _draw_indicator(self):
        if not self.canvas:
            return
        self.canvas.delete("indicator")
        size = self.indicator_size
        self.canvas.create_oval(
            self.x - size // 2,
            self.y - size // 2,
            self.x + size // 2,
            self.y + size // 2,
            outline="#FF8800",
            width=3,
            fill="",
            tags="indicator",
        )
        self.canvas.create_oval(
            self.x - size // 3,
            self.y - size // 3,
            self.x + size // 3,
            self.y + size // 3,
            fill="#FFD700",
            outline="#FFD700",
            tags="indicator",
        )
        self.canvas.create_line(
            self.x - size // 2,
            self.y,
            self.x + size // 2,
            self.y,
            fill="#FF8800",
            width=2,
            tags="indicator",
        )
        self.canvas.create_line(
            self.x,
            self.y - size // 2,
            self.x,
            self.y + size // 2,
            fill="#FF8800",
            width=2,
            tags="indicator",
        )
        self.canvas.create_oval(
            self.x - 3,
            self.y - 3,
            self.x + 3,
            self.y + 3,
            fill="white",
            outline="",
            tags="indicator",
        )

    def _process_queue(self):
        try:
            while True:
                msg = self.update_queue.get_nowait()
                if msg == "update":
                    self._draw_heatmap_grid()
                    self._draw_indicator()
        except queue.Empty:
            pass
        if self.is_running and self.root:
            self.root.after(20, self._process_queue)

    def show(self):
        if self.root:
            self.root.deiconify()

    def hide(self):
        if self.root:
            self.root.withdraw()

    def stop(self):
        self.is_running = False
        if self.root:
            self.root.quit()
            self.root.destroy()


# =========================
# HAND CONTROL STATE / GESTURES
# =========================
hand_points = [(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)]
selected_point = None
circle_radius = 15
hand_inverse = True
# ===== КОНСТАНТЫ УПРАВЛЕНИЯ КУРСОРОМ (из hand-control) =====
FIST_COOLDOWN_TIME = 0.2
SCROLL_COOLDOWN = 0.035
SINGLE_CLICK_COOLDOWN = 0.3
DOUBLE_CLICK_COOLDOWN = 0.5
DOUBLE_CLICK_HOLD_TIME = 1.0
DOUBLE_CLICK_WINDOW = 0.38
CLICK_GESTURE_TIMEOUT = 0.5
CLICK_CURSOR_LOCK_TIME = 0.06
PINCH_HOLD_DELAY = 0.30
HAND_EDGE_OVERSCAN = 0.28
CLICK_PRECISION_MOVE_SCALE = 0.28
FIST_HOLD_START_DELAY = 0.14
FIST_HOLD_RELEASE_DELAY = 0.18
HAND_MOVE_INTERVAL = 0.008  # Было 0.022 - уменьшено для плавности
HAND_CURSOR_DEADZONE_PIXELS = 2.5  # Меньше = более точное управление
HAND_CURSOR_DEADZONE_MAX_PIXELS = 6
HAND_SMOOTHING_MIN_ALPHA = 0.55  # Минимальная скорость реакции
HAND_SMOOTHING_MAX_ALPHA = 0.95  # Максимальная скорость реакции
HAND_FAST_DISTANCE_PIXELS = 160
SCROLL_REFERENCE_INTERVAL = 0.25
PINCH_CLOSE_SCALE = 0.48
PINCH_OPEN_SCALE = 0.78
PINCH_MIN_CLOSE_DISTANCE = 0.045
PINCH_MIN_OPEN_DISTANCE = 0.075
PINCH_Z_ALIGNMENT_MAX = 0.045
FACE_REJECTION_PADDING_X = 0.03
FACE_REJECTION_PADDING_Y = 0.06
FACE_HAND_OVERLAP_RATIO = 0.88
HAND_MIN_DETECTION_SCORE = 0.52
FACE_FILTER_INTERVAL = 0.30
HAND_EDGE_GESTURE_BLOCK_MARGIN = 0.035
HAND_GESTURE_RECOVERY_DELAY = 0.22
HAND_EDGE_SLOWDOWN_MARGIN = 0.12
HAND_EDGE_SLOWDOWN_FACTOR = 0.55
DRAG_GESTURE_CONFIDENCE_ACTIVATE = 0.78
DRAG_GESTURE_CONFIDENCE_RELEASE = 0.45
scroll_speed = 140
last_scroll_time = 0
last_single_click_time = 0
last_double_click_time = 0
last_fist_state = False
fist_cooldown = 0
hand_cursor_smooth_x = None
hand_cursor_smooth_y = None
hand_cursor_locked = False
cached_hand_face_exclusion_boxes = []
last_hand_face_filter_time = 0
click_state = "none"
last_click_gesture_time = 0
last_click_ready_detected = False
click_ready_start_time = 0
click_cursor_lock_until = 0
hand_gesture_block_until = 0
pinch_press_started_at = 0
pinch_was_pressed = False
drag_hold_active = False
fist_started_at = 0
last_fist_seen_at = 0
click_confidence = 0.0
scroll_up_confidence = 0.0
scroll_down_confidence = 0.0
fist_confidence = 0.0
drag_gesture_confidence = 0.0
last_hand_frame_time = time.time()
last_valid_hand_seen_at = time.time()
last_pinch_click_time = 0

pinch_release_started_at = 0
PINCH_RELEASE_DELAY = 0.14

PINCH_ACTIVATE_RATIO = 0.78
PINCH_RELEASE_RATIO = 1.10

CLICK_CONFIDENCE_ACTIVATE = 0.68
CLICK_CONFIDENCE_RELEASE = 0.42


def clamp(value, minimum, maximum):
    return max(minimum, min(maximum, value))


def update_confidence(value, active, dt, rise_time=0.08, fall_time=0.16):
    rise_rate = 1.0 / max(0.001, rise_time)
    fall_rate = 1.0 / max(0.001, fall_time)
    if active:
        value += dt * rise_rate
    else:
        value -= dt * fall_rate
    return clamp(value, 0.0, 1.0)


def get_hand_zone_bounds(points):
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    return min(xs), max(xs), min(ys), max(ys)


def get_hand_tracking_point(hand_landmarks):
    landmarks = hand_landmarks.landmark
    point_indexes = [0, 9]
    x = sum(landmarks[index].x for index in point_indexes) / len(point_indexes)
    y = sum(landmarks[index].y for index in point_indexes) / len(point_indexes)
    return x, y


def get_landmark_distance(point_a, point_b):
    return math.hypot(point_a.x - point_b.x, point_a.y - point_b.y)


def get_hand_scale(hand_landmarks):
    wrist = hand_landmarks.landmark[0]
    middle_mcp = hand_landmarks.landmark[9]
    index_mcp = hand_landmarks.landmark[5]
    pinky_mcp = hand_landmarks.landmark[17]
    palm_length = get_landmark_distance(wrist, middle_mcp)
    palm_width = get_landmark_distance(index_mcp, pinky_mcp)
    return max(0.001, palm_length, palm_width)


def get_pinch_metrics(hand_landmarks):
    thumb_tip = hand_landmarks.landmark[4]
    index_tip = hand_landmarks.landmark[8]
    pinch_distance = get_landmark_distance(thumb_tip, index_tip)
    pinch_z_delta = abs(thumb_tip.z - index_tip.z)
    hand_scale = get_hand_scale(hand_landmarks)
    close_distance = max(PINCH_MIN_CLOSE_DISTANCE, hand_scale * PINCH_CLOSE_SCALE)
    open_distance = max(PINCH_MIN_OPEN_DISTANCE, hand_scale * PINCH_OPEN_SCALE)
    return pinch_distance, close_distance, open_distance, pinch_z_delta


def get_hand_detection_score(handedness):
    try:
        return handedness.classification[0].score
    except Exception:
        return 1.0


def get_face_exclusion_boxes(face_results):
    boxes = []
    if not face_results or not face_results.multi_face_landmarks:
        return boxes
    for faceLms in face_results.multi_face_landmarks:
        xs = [landmark.x for landmark in faceLms.landmark]
        ys = [landmark.y for landmark in faceLms.landmark]
        if not xs or not ys:
            continue
        left = max(0.0, min(xs) - FACE_REJECTION_PADDING_X)
        right = min(1.0, max(xs) + FACE_REJECTION_PADDING_X)
        top = max(0.0, min(ys) - FACE_REJECTION_PADDING_Y)
        bottom = min(1.0, max(ys) + FACE_REJECTION_PADDING_Y)
        boxes.append((left, right, top, bottom))
    return boxes


def point_in_box(x, y, box):
    left, right, top, bottom = box
    return left <= x <= right and top <= y <= bottom


def is_hand_over_face(hand_landmarks, face_boxes):
    if not face_boxes:
        return False
    palm_x, palm_y = get_hand_tracking_point(hand_landmarks)
    wrist = hand_landmarks.landmark[0]
    fingertips = [4, 8, 12, 16, 20]
    for box in face_boxes:
        inside_count = 0
        for landmark in hand_landmarks.landmark:
            if point_in_box(landmark.x, landmark.y, box):
                inside_count += 1
        inside_ratio = inside_count / len(hand_landmarks.landmark)
        fingertips_inside = sum(
            1
            for index in fingertips
            if point_in_box(
                hand_landmarks.landmark[index].x, hand_landmarks.landmark[index].y, box
            )
        )
        wrist_inside = point_in_box(wrist.x, wrist.y, box)
        palm_inside = point_in_box(palm_x, palm_y, box)
        if (
            wrist_inside
            and palm_inside
            and fingertips_inside >= 4
            and inside_ratio >= FACE_HAND_OVERLAP_RATIO
        ):
            return True
    return False


def apply_hand_edge_overscan(value):
    if HAND_EDGE_OVERSCAN <= 0:
        return clamp(value, 0.0, 1.0)
    active_range = 1.0 - HAND_EDGE_OVERSCAN * 2
    if active_range <= 0:
        return clamp(value, 0.0, 1.0)
    return clamp((value - HAND_EDGE_OVERSCAN) / active_range, 0.0, 1.0)


def sync_hand_cursor_with_system():
    global state, hand_cursor_smooth_x, hand_cursor_smooth_y
    try:
        current_x, current_y = pyautogui.position()
        hand_cursor_smooth_x = float(current_x)
        hand_cursor_smooth_y = float(current_y)
        state.prev_x = int(current_x)
        state.prev_y = int(current_y)
        state.last_move_time = time.time()
    except Exception:
        pass


def reset_hand_gesture_state(release_mouse=False):
    global last_fist_state, pinch_press_started_at, pinch_release_started_at
    global pinch_was_pressed, drag_hold_active, click_state
    global click_confidence, scroll_up_confidence, scroll_down_confidence
    global fist_confidence, drag_gesture_confidence

    if release_mouse and state.mouse_pressed:
        if left_button_up():
            state.mouse_pressed = False

    last_fist_state = False
    pinch_press_started_at = 0
    pinch_release_started_at = 0
    pinch_was_pressed = False
    drag_hold_active = False
    click_state = "none"
    click_confidence = 0.0
    scroll_up_confidence = 0.0
    scroll_down_confidence = 0.0
    fist_confidence = 0.0
    drag_gesture_confidence = 0.0


def is_hand_in_visibility_zone(hand_landmarks, points, width, height):
    left, right, top, bottom = get_hand_zone_bounds(points)
    x_min = int(left * width)
    y_min = int(top * height)
    x_max = int(right * width)
    y_max = int(bottom * height)
    x_norm, y_norm = get_hand_tracking_point(hand_landmarks)
    x = int(x_norm * width)
    y = int(y_norm * height)
    if x < x_min or x > x_max or y < y_min or y > y_max:
        return False
    return True


def get_hand_edge_factor(hand_landmarks):
    try:
        key_points = [0, 5, 9, 13, 17]
        min_distance = 1.0
        for idx in key_points:
            lm = hand_landmarks.landmark[idx]
            edge_distance = min(lm.x, 1.0 - lm.x, lm.y, 1.0 - lm.y)
            min_distance = min(min_distance, edge_distance)
        if HAND_EDGE_SLOWDOWN_MARGIN <= 0:
            return 1.0
        return clamp(min_distance / HAND_EDGE_SLOWDOWN_MARGIN, 0.0, 1.0)
    except Exception:
        return 0.0


def can_recognize_hand_gestures(hand_landmarks):
    try:
        required_points = [4, 8, 12, 16, 20, 0, 5, 9, 13, 17]
        margin = HAND_EDGE_GESTURE_BLOCK_MARGIN
        for idx in required_points:
            lm = hand_landmarks.landmark[idx]
            if (
                lm.x <= margin
                or lm.x >= (1.0 - margin)
                or lm.y <= margin
                or lm.y >= (1.0 - margin)
            ):
                return False
        return True
    except Exception:
        return False


def recognize_fist_gesture(hand_landmarks):
    """Распознает жест кулака для зажима мыши"""
    try:
        point3 = hand_landmarks.landmark[3]
        point4 = hand_landmarks.landmark[4]
        point5 = hand_landmarks.landmark[5]
        point8 = hand_landmarks.landmark[8]
        point9 = hand_landmarks.landmark[9]
        point12 = hand_landmarks.landmark[12]
        point13 = hand_landmarks.landmark[13]
        point16 = hand_landmarks.landmark[16]
        point17 = hand_landmarks.landmark[17]
        point20 = hand_landmarks.landmark[20]

        fingers_bent = (
                point8.y > point5.y and
                point12.y > point9.y and
                point16.y > point13.y and
                point20.y > point17.y and
                point4.y > point8.y and
                point4.x < point3.x
        )
        return fingers_bent
    except Exception:
        return False


def recognize_click_ready_gesture(hand_landmarks):
    """Распознает жест готовности к клику"""
    try:
        pinch_distance, close_distance, open_distance, pinch_z_delta = get_pinch_metrics(
            hand_landmarks
        )
        return (
            close_distance * 1.02 < pinch_distance < open_distance
            and pinch_z_delta <= PINCH_Z_ALIGNMENT_MAX * 1.4
        )
    except Exception:
        return False


def recognize_click_pressed_gesture(hand_landmarks):
    global pinch_was_pressed, drag_hold_active

    try:
        pinch_distance, close_distance, open_distance, pinch_z_delta = get_pinch_metrics(
            hand_landmarks
        )

        # hysteresis
        if pinch_was_pressed or drag_hold_active:
            threshold = close_distance * PINCH_RELEASE_RATIO
        else:
            threshold = close_distance * PINCH_ACTIVATE_RATIO

        # Во время drag игнорируем Z jitter
        if drag_hold_active:
            z_ok = True
        else:
            z_ok = pinch_z_delta <= PINCH_Z_ALIGNMENT_MAX * 1.6

        return (
            pinch_distance <= threshold
            and z_ok
        )

    except Exception:
        return False


def recognize_click_released_gesture(hand_landmarks):
    try:
        pinch_distance, _, open_distance, pinch_z_delta = get_pinch_metrics(
            hand_landmarks
        )
        return pinch_distance >= open_distance
    except Exception:
        return True


def recognize_drag_hold_gesture(hand_landmarks):
    try:
        thumb_tip = hand_landmarks.landmark[4]
        middle_tip = hand_landmarks.landmark[12]
        index_tip = hand_landmarks.landmark[8]
        hand_scale = get_hand_scale(hand_landmarks)
        drag_threshold = max(PINCH_MIN_CLOSE_DISTANCE, hand_scale * 0.44)
        thumb_middle_dist = get_landmark_distance(thumb_tip, middle_tip)
        thumb_index_dist = get_landmark_distance(thumb_tip, index_tip)
        return (
            thumb_middle_dist <= drag_threshold
            and thumb_index_dist > drag_threshold * 1.15
        )
    except Exception:
        return False


def recognize_scroll_gesture(hand_landmarks):
    """Распознает жесты для прокрутки"""
    try:
        thumb_tip = hand_landmarks.landmark[4]
        thumb_base = hand_landmarks.landmark[2]
        index_tip = hand_landmarks.landmark[8]
        index_mcp = hand_landmarks.landmark[5]
        middle_tip = hand_landmarks.landmark[12]
        middle_mcp = hand_landmarks.landmark[9]
        ring_tip = hand_landmarks.landmark[16]
        ring_mcp = hand_landmarks.landmark[13]
        pinky_tip = hand_landmarks.landmark[20]
        pinky_mcp = hand_landmarks.landmark[17]

        index_bent = index_tip.y > index_mcp.y
        middle_bent = middle_tip.y > middle_mcp.y
        ring_bent = ring_tip.y > ring_mcp.y
        pinky_bent = pinky_tip.y > pinky_mcp.y

        if not (index_bent and middle_bent and ring_bent and pinky_bent):
            return None

        thumb_dx = abs(thumb_tip.x - thumb_base.x)
        thumb_dy = thumb_tip.y - thumb_base.y
        threshold = 0.065
        min_movement = 0.045

        if abs(thumb_dy) < min_movement:
            return None

        if abs(thumb_dy) < thumb_dx * 0.55:
            return None

        if thumb_dy < -threshold:
            return "scroll_up"
        elif thumb_dy > threshold:
            return "scroll_down"
        return None
    except Exception:
        return None


def handle_mouse_press(fist_detected):
    """Обрабатывает зажим и отпускание левой кнопки мыши"""
    global state, last_fist_state, fist_cooldown

    current_time = time.time()
    if current_time - fist_cooldown < FIST_COOLDOWN_TIME:
        return

    if fist_detected != last_fist_state:
        fist_cooldown = current_time
        last_fist_state = fist_detected

        if fist_detected and not state.mouse_pressed:
            if left_button_down():
                state.mouse_pressed = True
        elif not fist_detected and state.mouse_pressed:
            if left_button_up():
                state.mouse_pressed = False


def handle_pinch_drag_and_click(raw_click_pressed, current_time):
    global pinch_press_started_at
    global pinch_release_started_at
    global pinch_was_pressed
    global drag_hold_active
    global click_state
    global last_pinch_click_time
    global click_cursor_lock_until

    gesture_text = None
    gesture_color = None

    # =========================
    # START PRESS
    # =========================

    if raw_click_pressed and not pinch_was_pressed:
        pinch_press_started_at = current_time

    # =========================
    # START DRAG
    # =========================

    if raw_click_pressed:

        if (
            pinch_press_started_at
            and current_time - pinch_press_started_at >= PINCH_HOLD_DELAY
            and not drag_hold_active
        ):

            if not state.mouse_pressed:
                if left_button_down():
                    state.mouse_pressed = True

            drag_hold_active = True

            click_state = "dragging"

            gesture_text = "PINCH DRAG"
            gesture_color = (255, 100, 0)

    # =========================
    # DRAG RELEASE TOLERANCE
    # =========================

    effective_pressed = raw_click_pressed

    if drag_hold_active:

        if not raw_click_pressed:

            if pinch_release_started_at == 0:
                pinch_release_started_at = current_time

            release_duration = (
                current_time - pinch_release_started_at
            )

            # tolerance ONLY during drag
            if release_duration < PINCH_RELEASE_DELAY:
                effective_pressed = True

        else:
            pinch_release_started_at = 0

    # =========================
    # RELEASE
    # =========================

    if pinch_was_pressed and not effective_pressed:

        hold_duration = (
            current_time - pinch_press_started_at
            if pinch_press_started_at
            else 0
        )

        pinch_press_started_at = 0

        # RELEASE DRAG

        if drag_hold_active:

            if left_button_up():
                state.mouse_pressed = False

            drag_hold_active = False

            click_state = "none"

            gesture_text = "DRAG RELEASE"
            gesture_color = (0, 255, 0)

        # NORMAL CLICK

        elif hold_duration < PINCH_HOLD_DELAY:

            if (
                last_pinch_click_time > 0
                and current_time - last_pinch_click_time <= DOUBLE_CLICK_WINDOW
            ):

                if handle_double_click():

                    click_state = "clicked"

                    last_pinch_click_time = 0

                    gesture_text = "PINCH DOUBLE CLICK"
                    gesture_color = (0, 255, 255)

            else:

                if handle_single_click():

                    click_state = "clicked"

                    last_pinch_click_time = current_time

                    gesture_text = "PINCH CLICK"
                    gesture_color = (0, 255, 0)

    pinch_was_pressed = effective_pressed

    return gesture_text, gesture_color


def handle_scroll_gesture(scroll_direction):
    """Обрабатывает жесты прокрутки"""
    global last_scroll_time, scroll_speed
    current_time = time.time()
    if current_time - last_scroll_time < SCROLL_COOLDOWN:
        return False
    scroll_amount = max(1, int(round(scroll_speed * SCROLL_COOLDOWN / SCROLL_REFERENCE_INTERVAL)))
    if scroll_direction == "scroll_up":
        if not vertical_scroll(scroll_amount):
            return False
    elif scroll_direction == "scroll_down":
        if not vertical_scroll(-scroll_amount):
            return False
    else:
        return False
    last_scroll_time = current_time
    return True


def handle_single_click():
    """Обрабатывает одиночный клик"""
    global last_single_click_time
    current_time = time.time()
    if current_time - last_single_click_time < SINGLE_CLICK_COOLDOWN:
        return False
    try:
        if not left_button_click():
            return False
        last_single_click_time = current_time
        return True
    except Exception:
        return False


def handle_double_click():
    """Обрабатывает двойной клик"""
    global last_double_click_time
    current_time = time.time()
    if current_time - last_double_click_time < DOUBLE_CLICK_COOLDOWN:
        return False
    try:
        if not left_button_double_click():
            return False
        last_double_click_time = current_time
        return True
    except Exception:
        return False


def move_cursor(
    hand_landmarks,
    width,
    height,
    cursor_locked=False,
    screen_left=0,
    screen_top=0,
    movement_scale=1.0,
):
    global state, hand_inverse, hand_cursor_locked
    if cursor_locked:
        if not hand_cursor_locked:
            sync_hand_cursor_with_system()
        hand_cursor_locked = True
        return
    if hand_cursor_locked:
        sync_hand_cursor_with_system()
        hand_cursor_locked = False
    x_cam, y_cam = get_hand_tracking_point(hand_landmarks)
    if hand_inverse:
        x_cam = 1.0 - x_cam
    xn = apply_hand_edge_overscan(x_cam)
    yn = apply_hand_edge_overscan(y_cam)
    screen_x = screen_left + int(round(xn * (width - 1)))
    screen_y = screen_top + int(round(yn * (height - 1)))
    screen_x = clamp(screen_x, screen_left, screen_left + width - 1)
    screen_y = clamp(screen_y, screen_top, screen_top + height - 1)
    edge_factor = get_hand_edge_factor(hand_landmarks)
    if edge_factor < 1.0:
        slowdown = HAND_EDGE_SLOWDOWN_FACTOR * (1.0 - edge_factor)
        screen_x = int(
            round(state.prev_x + (screen_x - state.prev_x) * (1.0 - slowdown))
        )
        screen_y = int(
            round(state.prev_y + (screen_y - state.prev_y) * (1.0 - slowdown))
        )
        screen_x = clamp(screen_x, screen_left, screen_left + width - 1)
        screen_y = clamp(screen_y, screen_top, screen_top + height - 1)
    movement_scale = clamp(movement_scale, 0.05, 1.0)
    if movement_scale < 0.999:
        screen_x = int(round(state.prev_x + (screen_x - state.prev_x) * movement_scale))
        screen_y = int(round(state.prev_y + (screen_y - state.prev_y) * movement_scale))
        screen_x = clamp(screen_x, screen_left, screen_left + width - 1)
        screen_y = clamp(screen_y, screen_top, screen_top + height - 1)
    state.prev_x, state.prev_y, state.last_move_time = optimized_move(
        screen_x, screen_y, state.last_move_time, state.prev_x, state.prev_y
    )


def draw_visibility_zone(image, points):
    height, width, _ = image.shape
    zone_points = [
        (int(points[0][0] * width), int(points[0][1] * height)),
        (int(points[1][0] * width), int(points[1][1] * height)),
        (int(points[2][0] * width), int(points[2][1] * height)),
        (int(points[3][0] * width), int(points[3][1] * height)),
    ]
    cv2.polylines(
        image, [np.array(zone_points)], isClosed=True, color=(0, 255, 0), thickness=5
    )
    for i, (px, py) in enumerate(points):
        center = (int(px * width), int(py * height))
        color = (0, 0, 255) if selected_point == i else (255, 0, 0)
        cv2.circle(image, center, circle_radius, color, -1)
        cv2.putText(
            image,
            str(i + 1),
            (center[0] - 5, center[1] + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
        )


class HeadPoseTracker:
    def __init__(self, smooth_factor=0.5):
        self.smooth_factor = smooth_factor
        self.last_yaw = 0
        self.last_pitch = 0
        self.last_roll = 0
        self.history_size = 5
        self.yaw_history = deque(maxlen=self.history_size)
        self.pitch_history = deque(maxlen=self.history_size)
        self.roll_history = deque(maxlen=self.history_size)
        self.calibrated_neutral_yaw = 0
        self.calibrated_neutral_pitch = 0
        self.calibrated_neutral_roll = 0
        self.head_calibrated = False
        self.yaw_compensation_strength = 0.25
        self.pitch_compensation_strength = 0.25
        self.roll_compensation_strength = 0.1
        self.max_compensation = 0.4

    def calculate_head_pose(self, face_landmarks, image_width, image_height):
        try:
            left_brow_inner = face_landmarks.landmark[LEFT_EYEBROW_INNER]
            right_brow_inner = face_landmarks.landmark[RIGHT_EYEBROW_INNER]
            left_brow_outer = face_landmarks.landmark[LEFT_EYEBROW_OUTER]
            right_brow_outer = face_landmarks.landmark[RIGHT_EYEBROW_OUTER]
            nose_tip = face_landmarks.landmark[NOSE_TIP]
            chin = face_landmarks.landmark[CHIN]
            forehead = face_landmarks.landmark[FOREHEAD_CENTER]
            face_width = abs(right_brow_outer.x - left_brow_outer.x)
            if face_width > 0:
                brow_center_x = (left_brow_inner.x + right_brow_inner.x) / 2
                nose_offset = (nose_tip.x - brow_center_x) / face_width
                yaw = nose_offset * 1.5
            else:
                yaw = 0
            face_height = chin.y - forehead.y
            if face_height > 0:
                nose_position_ratio = (nose_tip.y - forehead.y) / face_height
                pitch = (nose_position_ratio - 0.6) * 2.0
            else:
                pitch = 0
            face_height_norm = face_height if face_height > 0 else 1
            brow_height_diff = left_brow_inner.y - right_brow_inner.y
            roll = (brow_height_diff / face_height_norm) * 1.5
            yaw = max(-1.0, min(1.0, yaw))
            pitch = max(-1.0, min(1.0, pitch))
            roll = max(-1.0, min(1.0, roll))
            self.yaw_history.append(yaw)
            self.pitch_history.append(pitch)
            self.roll_history.append(roll)
            yaw = np.mean(self.yaw_history)
            pitch = np.mean(self.pitch_history)
            roll = np.mean(self.roll_history)
            yaw = self.smooth_factor * yaw + (1 - self.smooth_factor) * self.last_yaw
            pitch = (
                self.smooth_factor * pitch + (1 - self.smooth_factor) * self.last_pitch
            )
            roll = self.smooth_factor * roll + (1 - self.smooth_factor) * self.last_roll
            if self.head_calibrated:
                yaw -= self.calibrated_neutral_yaw
                pitch -= self.calibrated_neutral_pitch
                roll -= self.calibrated_neutral_roll
            self.last_yaw = yaw
            self.last_pitch = pitch
            self.last_roll = roll
            return yaw, pitch, roll
        except Exception as e:
            return self.last_yaw, self.last_pitch, self.last_roll

    def get_screen_compensation(self, screen_width, screen_height):
        yaw_offset = np.tanh(self.last_yaw * 3.0) * self.yaw_compensation_strength
        pitch_offset = np.tanh(self.last_pitch * 3.0) * self.pitch_compensation_strength
        yaw_offset = max(-self.max_compensation, min(self.max_compensation, yaw_offset))
        pitch_offset = max(
            -self.max_compensation, min(self.max_compensation, pitch_offset)
        )
        comp_x = int(yaw_offset * screen_width)
        comp_y = int(pitch_offset * screen_height)
        return comp_x, comp_y

    def reset_calibration(self):
        self.head_calibrated = False
        self.calibrated_neutral_yaw = 0
        self.calibrated_neutral_pitch = 0
        self.calibrated_neutral_roll = 0
        print("Head calibration reset")

    def set_compensation_strength(
        self, yaw_strength=None, pitch_strength=None, roll_strength=None
    ):
        if yaw_strength is not None:
            self.yaw_compensation_strength = max(0, min(0.5, yaw_strength))
        if pitch_strength is not None:
            self.pitch_compensation_strength = max(0, min(0.5, pitch_strength))
        if roll_strength is not None:
            self.roll_compensation_strength = max(0, min(0.5, roll_strength))
        print(
            f"Compensation strengths: Yaw={self.yaw_compensation_strength:.2f}, "
            f"Pitch={self.pitch_compensation_strength:.2f}, Roll={self.roll_compensation_strength:.2f}"
        )

    def calibrate_neutral_pose(self, face_landmarks, image_width, image_height):
        yaw, pitch, roll = self.calculate_head_pose(
            face_landmarks, image_width, image_height
        )
        self.calibrated_neutral_yaw = yaw
        self.calibrated_neutral_pitch = pitch
        self.calibrated_neutral_roll = roll
        self.head_calibrated = True
        print(f"вњ“ Head calibrated: yaw={yaw:.3f}, pitch={pitch:.3f}, roll={roll:.3f}")


HYBRID_MODE_ENABLED = True
HEAD_TRACKING_THRESHOLD = 0.25
EYE_ONLY_THRESHOLD = 0.12
BLEND_ZONE_START = 0.12
BLEND_ZONE_END = 0.25
SMOOTH_TRANSITION = True
TRANSITION_HISTORY_SIZE = 10
CALIB_AUTO_CAPTURE_DELAY = 1.5
CALIB_HISTORY_FRAMES = 10
CALIB_STABILITY_THRESHOLD_PX = 20
CALIB_AVERAGING_WINDOW = 1.0
DEAD_ZONE_ENABLED = True
DEAD_ZONE_RADIUS = 30
DEAD_ZONE_SMOOTH_FACTOR = 0.3
DEAD_ZONE_HYSTERESIS = 1.2
EDGE_COMPENSATION_ENABLED = True
BOTTOM_COMPENSATION_START = 0.40
BOTTOM_COMPENSATION_FACTOR = 2.8
BOTTOM_CORNER_START = 0.60
BOTTOM_CORNER_FACTOR = 2.2
TOP_COMPENSATION_START = 0.45
TOP_COMPENSATION_FACTOR = 1.3
TOP_CORNER_START = 0.25
TOP_CORNER_FACTOR = 1.2
SIDE_COMPENSATION_START = 0.25
SIDE_COMPENSATION_FACTOR = 1.3
SIDE_CORNER_START = 0.15
SIDE_CORNER_FACTOR = 1.2
EYE_WEIGHTS_ENABLED = True
EYE_WEIGHTS_MIN = 0.3
EYE_WEIGHTS_MAX = 0.7


class HybridGazeTracker:
    def __init__(self, screen_width, screen_height):
        self.screen_width = screen_width
        self.screen_height = screen_height
        self.MODE_EYE_ONLY = "eye_only"
        self.MODE_HYBRID = "hybrid"
        self.MODE_HEAD_ONLY = "head_only"
        self.current_mode = self.MODE_EYE_ONLY
        self.last_mode = self.MODE_EYE_ONLY
        self.transition_history = deque(maxlen=TRANSITION_HISTORY_SIZE)
        self.blend_factor = 0.0
        self.head_calibration = {
            "center_x": screen_width // 2,
            "center_y": screen_height // 2,
            "range_x": screen_width // 3,
            "range_y": screen_height // 3,
            "calibrated": False,
        }
        self.eye_position_filter = deque(maxlen=5)
        self.head_position_filter = deque(maxlen=5)
        self.final_position_filter = deque(maxlen=8)
        self.debug_info = {
            "yaw": 0,
            "pitch": 0,
            "eye_x": 0,
            "eye_y": 0,
            "head_x": 0,
            "head_y": 0,
            "blend": 0,
            "mode": "eye_only",
        }

    def calculate_blend_factor(self, yaw_abs, pitch_abs):
        max_angle = max(yaw_abs, pitch_abs)
        if max_angle <= EYE_ONLY_THRESHOLD:
            blend = 0.0
        elif max_angle >= HEAD_TRACKING_THRESHOLD:
            blend = 1.0
        else:
            blend = (max_angle - EYE_ONLY_THRESHOLD) / (
                HEAD_TRACKING_THRESHOLD - EYE_ONLY_THRESHOLD
            )
            blend = max(0.0, min(1.0, blend))
        if SMOOTH_TRANSITION:
            self.transition_history.append(blend)
            blend = np.mean(self.transition_history)
        return blend

    def get_head_position(self, yaw, pitch):
        if not self.head_calibration["calibrated"]:
            return self.screen_width // 2, self.screen_height // 2
        sensitivity = 2.5
        offset_x = np.tanh(yaw * sensitivity) * self.head_calibration["range_x"]
        offset_y = np.tanh(pitch * sensitivity) * self.head_calibration["range_y"]
        x = self.head_calibration["center_x"] + int(offset_x)
        y = self.head_calibration["center_y"] + int(offset_y)
        x = max(0, min(self.screen_width - 1, x))
        y = max(0, min(self.screen_height - 1, y))
        self.head_position_filter.append((x, y))
        if len(self.head_position_filter) > 0:
            smooth_x = int(np.mean([p[0] for p in self.head_position_filter]))
            smooth_y = int(np.mean([p[1] for p in self.head_position_filter]))
            return smooth_x, smooth_y
        return x, y

    def calibrate_head(self, face_landmarks, image_width, image_height, head_tracker):
        if head_tracker and head_tracker.head_calibrated:
            neutral_yaw = head_tracker.calibrated_neutral_yaw
            neutral_pitch = head_tracker.calibrated_neutral_pitch
            self.head_calibration["center_x"] = self.screen_width // 2
            self.head_calibration["center_y"] = self.screen_height // 2
            self.head_calibration["range_x"] = self.screen_width // 3
            self.head_calibration["range_y"] = self.screen_height // 3
            self.head_calibration["calibrated"] = True
            print(
                f"вњ“ Head tracking calibrated: center=({self.head_calibration['center_x']}, "
                f"{self.head_calibration['center_y']}), range=({self.head_calibration['range_x']}, "
                f"{self.head_calibration['range_y']})"
            )

    def update(self, gaze_x, gaze_y, yaw, pitch):
        if gaze_x is None or gaze_y is None:
            return None, None
        yaw_abs = abs(yaw)
        pitch_abs = abs(pitch)
        self.blend_factor = self.calculate_blend_factor(yaw_abs, pitch_abs)
        head_x, head_y = self.get_head_position(yaw, pitch)
        self.eye_position_filter.append((gaze_x, gaze_y))
        if len(self.eye_position_filter) > 0:
            eye_x = int(np.mean([p[0] for p in self.eye_position_filter]))
            eye_y = int(np.mean([p[1] for p in self.eye_position_filter]))
        else:
            eye_x, eye_y = gaze_x, gaze_y
        if self.blend_factor <= 0.01:
            self.current_mode = self.MODE_EYE_ONLY
            final_x, final_y = eye_x, eye_y
        elif self.blend_factor >= 0.99:
            self.current_mode = self.MODE_HEAD_ONLY
            final_x, final_y = head_x, head_y
        else:
            self.current_mode = self.MODE_HYBRID
            final_x = int(eye_x * (1 - self.blend_factor) + head_x * self.blend_factor)
            final_y = int(eye_y * (1 - self.blend_factor) + head_y * self.blend_factor)
        self.final_position_filter.append((final_x, final_y))
        if len(self.final_position_filter) > 0:
            final_x = int(np.mean([p[0] for p in self.final_position_filter]))
            final_y = int(np.mean([p[1] for p in self.final_position_filter]))
        self.debug_info = {
            "yaw": yaw,
            "pitch": pitch,
            "eye_x": eye_x,
            "eye_y": eye_y,
            "head_x": head_x,
            "head_y": head_y,
            "blend": self.blend_factor,
            "mode": self.current_mode,
            "yaw_abs": yaw_abs,
            "pitch_abs": pitch_abs,
        }
        return final_x, final_y

    def draw_debug_info(self, image):
        h, w = image.shape[:2]
        y_offset = 250
        if self.current_mode == self.MODE_EYE_ONLY:
            mode_color = (0, 255, 0)
            mode_text = "EYE ONLY"
        elif self.current_mode == self.MODE_HEAD_ONLY:
            mode_color = (255, 100, 0)
            mode_text = "HEAD ONLY"
        else:
            mode_color = (255, 255, 0)
            mode_text = "HYBRID"
        cv2.putText(
            image,
            f"Mode: {mode_text}",
            (10, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            mode_color,
            2,
        )
        y_offset += 25
        cv2.putText(
            image,
            f"Blend: {self.blend_factor:.2f}",
            (10, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (200, 200, 200),
            1,
        )
        y_offset += 20
        yaw = self.debug_info.get("yaw", 0)
        pitch = self.debug_info.get("pitch", 0)
        yaw_abs = self.debug_info.get("yaw_abs", abs(yaw))
        pitch_abs = self.debug_info.get("pitch_abs", abs(pitch))
        cv2.putText(
            image,
            f"Yaw: {yaw:.3f} (abs: {yaw_abs:.3f})",
            (10, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 200, 100),
            1,
        )
        y_offset += 20
        cv2.putText(
            image,
            f"Pitch: {pitch:.3f} (abs: {pitch_abs:.3f})",
            (10, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 200, 100),
            1,
        )
        y_offset += 25
        eye_x = self.debug_info.get("eye_x", 0)
        eye_y = self.debug_info.get("eye_y", 0)
        head_x = self.debug_info.get("head_x", 0)
        head_y = self.debug_info.get("head_y", 0)
        cv2.putText(
            image,
            f"Eye: ({eye_x}, {eye_y})",
            (10, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 0),
            1,
        )
        y_offset += 18
        cv2.putText(
            image,
            f"Head: ({head_x}, {head_y})",
            (10, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 100, 0),
            1,
        )
        y_offset += 25
        bar_x = 10
        bar_y = y_offset
        bar_width = 200
        bar_height = 10
        cv2.rectangle(
            image,
            (bar_x, bar_y),
            (bar_x + bar_width, bar_y + bar_height),
            (50, 50, 50),
            -1,
        )
        eye_zone_end = int(bar_width * (EYE_ONLY_THRESHOLD / HEAD_TRACKING_THRESHOLD))
        cv2.rectangle(
            image,
            (bar_x, bar_y),
            (bar_x + eye_zone_end, bar_y + bar_height),
            (0, 255, 0),
            -1,
        )
        cv2.rectangle(
            image,
            (bar_x + eye_zone_end, bar_y),
            (bar_x + bar_width, bar_y + bar_height),
            (0, 255, 255),
            -1,
        )
        current_pos = bar_x + int(
            bar_width * min(1.0, yaw_abs / HEAD_TRACKING_THRESHOLD)
        )
        cv2.line(
            image,
            (current_pos, bar_y - 3),
            (current_pos, bar_y + bar_height + 3),
            (255, 255, 255),
            2,
        )
        cv2.putText(
            image,
            "Eye Only -> Hybrid -> Head Only",
            (bar_x, bar_y - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (150, 150, 150),
            1,
        )
        return image


def toggle_hybrid_mode():
    global HYBRID_MODE_ENABLED
    HYBRID_MODE_ENABLED = not HYBRID_MODE_ENABLED
    print(f"Hybrid mode: {'ON' if HYBRID_MODE_ENABLED else 'OFF'}")


class DeadZoneFilter:
    def __init__(self, radius=15, smooth_factor=0.3, hysteresis=1.2):
        self.radius = radius
        self.smooth_factor = smooth_factor
        self.hysteresis = hysteresis
        self.current_x = None
        self.current_y = None
        self.target_x = None
        self.target_y = None
        self.is_in_dead_zone = False

    def update(self, raw_x, raw_y):
        if raw_x is None or raw_y is None:
            return raw_x, raw_y
        if self.current_x is None:
            self.current_x = raw_x
            self.current_y = raw_y
            self.target_x = raw_x
            self.target_y = raw_y
            return raw_x, raw_y
        self.target_x = (
            self.target_x * (1 - self.smooth_factor) + raw_x * self.smooth_factor
        )
        self.target_y = (
            self.target_y * (1 - self.smooth_factor) + raw_y * self.smooth_factor
        )
        dx = self.target_x - self.current_x
        dy = self.target_y - self.current_y
        distance = math.sqrt(dx * dx + dy * dy)
        if self.is_in_dead_zone:
            effective_radius = self.radius * self.hysteresis
        else:
            effective_radius = self.radius
        if distance > effective_radius:
            self.is_in_dead_zone = False
            angle = math.atan2(dy, dx)
            move_distance = distance - effective_radius
            self.current_x += math.cos(angle) * move_distance
            self.current_y += math.sin(angle) * move_distance
        else:
            self.is_in_dead_zone = True
            if distance > 0:
                pull_strength = 0.05
                self.current_x += dx * pull_strength
                self.current_y += dy * pull_strength
        return int(self.current_x), int(self.current_y)

    def draw_debug_info(self, image, center_x, center_y):
        if not DEAD_ZONE_ENABLED:
            return image
        overlay = image.copy()
        color = (100, 100, 100) if self.is_in_dead_zone else (100, 200, 100)
        cv2.circle(overlay, (center_x, center_y), self.radius, color, -1)
        cv2.addWeighted(overlay, 0.2, image, 0.8, 0, image)
        cv2.circle(image, (center_x, center_y), self.radius, (200, 200, 200), 1)
        if self.is_in_dead_zone:
            cv2.circle(image, (center_x, center_y), 5, (0, 255, 255), -1)
        return image

    def reset(self):
        self.current_x = None
        self.current_y = None
        self.target_x = None
        self.target_y = None
        self.is_in_dead_zone = False


dead_zone_filter = DeadZoneFilter(
    radius=DEAD_ZONE_RADIUS,
    smooth_factor=DEAD_ZONE_SMOOTH_FACTOR,
    hysteresis=DEAD_ZONE_HYSTERESIS,
)
# =========================
# EYE TRACKING STATE / CALIBRATION
# =========================
LEFT_IRIS = [474, 475, 476, 477]
RIGHT_IRIS = [469, 470, 471, 472]
LEFT_EYE = [
    362,
    382,
    381,
    380,
    374,
    373,
    390,
    249,
    263,
    466,
    388,
    387,
    386,
    385,
    384,
    398,
]
RIGHT_EYE = [
    33,
    7,
    163,
    144,
    145,
    153,
    154,
    155,
    133,
    173,
    157,
    158,
    159,
    160,
    161,
    246,
]
GRID_COLS = 5
GRID_ROWS = 6
heatmap_active = False
heatmap_start_time = 0
heatmap_data = None
current_grid_segment = None
last_grid_update_time = 0
GRID_UPDATE_INTERVAL = 0.1
eye_calibrated = False
calibration_points = []
sensitivity = 1.0
smooth_factor = 0.3
last_eye_position = None
EYE_MOVEMENT_RANGE_X = 1.0
EYE_MOVEMENT_RANGE_Y = 1.0
GAZE_SMOOTHING_ENABLED = True
GAZE_HISTORY_SIZE = 10
MIN_MOVEMENT_THRESHOLD = 3
MOUSE_SMOOTHING = 0.7
mouse_history_size = 5
mouse_x_history = deque(maxlen=mouse_history_size)
mouse_y_history = deque(maxlen=mouse_history_size)
HEATMAP_COLORS = [
    (0, 0, 255),
    (0, 100, 255),
    (0, 200, 255),
    (0, 255, 255),
    (0, 255, 150),
    (0, 255, 0),
    (150, 255, 0),
    (255, 255, 0),
    (255, 200, 0),
    (255, 150, 0),
    (255, 100, 0),
    (255, 0, 0),
]
CALIBRATION_AUTO_CAPTURE = True
CALIBRATION_CAPTURE_DELAY = 2.0
CALIBRATION_STABILITY_THRESHOLD = 0.03


class GazeSmoother:
    def __init__(self, window_size=10, smooth_factor=0.7):
        self.window_size = window_size
        self.smooth_factor = smooth_factor
        self.x_history = deque(maxlen=window_size)
        self.y_history = deque(maxlen=window_size)
        self.last_smoothed_x = None
        self.last_smoothed_y = None
        self.velocity_x = 0
        self.velocity_y = 0
        self.last_time = time.time()

    def add_point(self, x, y):
        if x is not None and y is not None:
            self.x_history.append(x)
            self.y_history.append(y)
            current_time = time.time()
            dt = current_time - self.last_time
            if dt > 0 and self.last_smoothed_x is not None:
                self.velocity_x = (x - self.last_smoothed_x) / dt
                self.velocity_y = (y - self.last_smoothed_y) / dt
            self.last_time = current_time

    def get_smoothed(self, x, y):
        if x is None or y is None:
            return x, y
        self.add_point(x, y)
        if len(self.x_history) < 2:
            self.last_smoothed_x = x
            self.last_smoothed_y = y
            return x, y
        if len(self.x_history) >= 3:
            median_x = np.median(list(self.x_history))
            median_y = np.median(list(self.y_history))
        else:
            median_x = x
            median_y = y
        if self.last_smoothed_x is None:
            smoothed_x = median_x
            smoothed_y = median_y
        else:
            smoothed_x = (
                self.smooth_factor * median_x
                + (1 - self.smooth_factor) * self.last_smoothed_x
            )
            smoothed_y = (
                self.smooth_factor * median_y
                + (1 - self.smooth_factor) * self.last_smoothed_y
            )
        if self.last_smoothed_x is not None:
            dx = abs(smoothed_x - self.last_smoothed_x)
            dy = abs(smoothed_y - self.last_smoothed_y)
            if dx < MIN_MOVEMENT_THRESHOLD and dy < MIN_MOVEMENT_THRESHOLD:
                smoothed_x = self.last_smoothed_x
                smoothed_y = self.last_smoothed_y
        self.last_smoothed_x = smoothed_x
        self.last_smoothed_y = smoothed_y
        return int(smoothed_x), int(smoothed_y)

    def reset(self):
        self.x_history.clear()
        self.y_history.clear()
        self.last_smoothed_x = None
        self.last_smoothed_y = None
        self.velocity_x = 0
        self.velocity_y = 0
        self.last_time = time.time()


def generate_calibration_points(screen_width, screen_height):
    points = []
    point_id = 0
    points.append((0.5, 0.5, "Center", point_id))
    point_id += 1
    circles = [
        (0.15, 4, "Inner"),
        (0.30, 8, "Mid"),
        (0.45, 12, "Outer"),
    ]
    angle_offset = 0
    for radius, num_points, prefix in circles:
        for i in range(num_points):
            angle = angle_offset + (2 * math.pi * i / num_points)
            x = 0.5 + radius * math.cos(angle)
            y = 0.5 + radius * math.sin(angle)
            if abs(x - 0.5) < 0.05 and y < 0.5:
                direction = "Top"
            elif abs(x - 0.5) < 0.05 and y > 0.5:
                direction = "Bottom"
            elif abs(y - 0.5) < 0.05 and x < 0.5:
                direction = "Left"
            elif abs(y - 0.5) < 0.05 and x > 0.5:
                direction = "Right"
            elif x < 0.5 and y < 0.5:
                direction = "Top-Left"
            elif x > 0.5 and y < 0.5:
                direction = "Top-Right"
            elif x < 0.5 and y > 0.5:
                direction = "Bottom-Left"
            else:
                direction = "Bottom-Right"
            name = f"{prefix}-{direction}"
            points.append((x, y, name, point_id))
            point_id += 1
        angle_offset += 0.3
    corners = [
        (0.95, 0.95, "Corner-Bottom-Right"),
        (0.05, 0.95, "Corner-Bottom-Left"),
        (0.05, 0.05, "Corner-Top-Left"),
        (0.95, 0.05, "Corner-Top-Right"),
    ]
    for x, y, name in corners:
        points.append((x, y, name, point_id))
        point_id += 1
    return points


class AdvancedEyeCalibrator:
    def __init__(self, screen_width, screen_height):
        self.screen_width = screen_width
        self.screen_height = screen_height
        self.calibration_data = []
        self.current_point = 0
        self.calibrating = False
        self.calibration_complete = False
        self.calibration_start_time = 0
        self.blink_state = False
        self.last_blink_time = 0
        self.partial_calibration_mode = False
        self.selected_point_idx = -1
        self.eye_data_buffer = []
        self.buffer_max_seconds = 1.0
        self._pending_avg_eye_data = None
        self.capture_delay = CALIB_AUTO_CAPTURE_DELAY
        self.stability_threshold_px = CALIB_STABILITY_THRESHOLD_PX
        self.buffer_max_seconds = CALIB_AVERAGING_WINDOW
        self.points = []
        point_id = 0
        self.left_eye_weight = 0.5
        self.right_eye_weight = 0.5
        self.points = generate_calibration_points(screen_width, screen_height)
        print(f"Generated {len(self.points)} calibration points in spiral order")
        self.auto_capture_enabled = True
        self.capture_delay = 2.0
        self.capture_timer = 0
        self.stable_gaze_start_time = 0
        self.last_gaze_position = None
        self.stability_threshold = 0.03
        self.manual_mode = False
        self.left_x_coeffs = None
        self.left_y_coeffs = None
        self.right_x_coeffs = None
        self.right_y_coeffs = None
        self.left_x_mean = 0.5
        self.left_y_mean = 0.5
        self.right_x_mean = 0.5
        self.right_y_mean = 0.5
        self.left_x_range = 0.1
        self.left_y_range = 0.1
        self.right_x_range = 0.1
        self.right_y_range = 0.1
        self.load_calibration()

    def load_calibration(self):
        try:
            if os.path.exists("advanced_eye_calibration.json"):
                with open("advanced_eye_calibration.json", "r", encoding="utf-8") as f:
                    data = json.load(f)
                self.calibration_data = data.get("calibration_data", [])
                if len(self.calibration_data) >= len(self.points):
                    self.calibration_complete = True
                    coeffs = data.get("coefficients", {})
                    self.left_x_coeffs = (
                        np.array(coeffs.get("left_x", []))
                        if coeffs.get("left_x")
                        else None
                    )
                    self.left_y_coeffs = (
                        np.array(coeffs.get("left_y", []))
                        if coeffs.get("left_y")
                        else None
                    )
                    self.right_x_coeffs = (
                        np.array(coeffs.get("right_x", []))
                        if coeffs.get("right_x")
                        else None
                    )
                    self.right_y_coeffs = (
                        np.array(coeffs.get("right_y", []))
                        if coeffs.get("right_y")
                        else None
                    )
                    norm = data.get("normalization", {})
                    self.left_x_mean = norm.get("left_x_mean", 0.5)
                    self.left_y_mean = norm.get("left_y_mean", 0.5)
                    self.right_x_mean = norm.get("right_x_mean", 0.5)
                    self.right_y_mean = norm.get("right_y_mean", 0.5)
                    self.left_x_range = norm.get("left_x_range", 0.1)
                    self.left_y_range = norm.get("left_y_range", 0.1)
                    self.right_x_range = norm.get("right_x_range", 0.1)
                    self.right_y_range = norm.get("right_y_range", 0.1)
                    eye_weights = data.get("eye_weights", {})
                    self.left_eye_weight = eye_weights.get("left", 0.5)
                    self.right_eye_weight = eye_weights.get("right", 0.5)
                    print(
                        f"вњ“ Calibration loaded from file (Left weight: {self.left_eye_weight:.3f}, Right weight: {self.right_eye_weight:.3f})"
                    )
                    return True
            print("в„№ No calibration file found")
            return False
        except Exception as e:
            print(f"вњ— Error loading calibration: {e}")
            return False

    def save_calibration(self):
        try:
            if self.calibration_complete:
                self.calculate_eye_weights()
            calibration_summary = {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "points_calibrated": len(self.calibration_data),
                "screen_width": self.screen_width,
                "screen_height": self.screen_height,
                "calibration_data": self.calibration_data,
                "coefficients": {
                    "left_x": (
                        self.left_x_coeffs.tolist()
                        if self.left_x_coeffs is not None
                        else []
                    ),
                    "left_y": (
                        self.left_y_coeffs.tolist()
                        if self.left_y_coeffs is not None
                        else []
                    ),
                    "right_x": (
                        self.right_x_coeffs.tolist()
                        if self.right_x_coeffs is not None
                        else []
                    ),
                    "right_y": (
                        self.right_y_coeffs.tolist()
                        if self.right_y_coeffs is not None
                        else []
                    ),
                },
                "normalization": {
                    "left_x_mean": float(self.left_x_mean),
                    "left_y_mean": float(self.left_y_mean),
                    "right_x_mean": float(self.right_x_mean),
                    "right_y_mean": float(self.right_y_mean),
                    "left_x_range": float(self.left_x_range),
                    "left_y_range": float(self.left_y_range),
                    "right_x_range": float(self.right_x_range),
                    "right_y_range": float(self.right_y_range),
                },
                "eye_weights": {
                    "left": float(self.left_eye_weight),
                    "right": float(self.right_eye_weight),
                    "enabled": EYE_WEIGHTS_ENABLED,
                },
            }
            save_json_data("advanced_eye_calibration.json", calibration_summary)
            print(
                f"вњ“ Calibration saved (Left weight: {self.left_eye_weight:.3f}, Right weight: {self.right_eye_weight:.3f})"
            )
            return True
        except Exception as e:
            print(f"вњ— Error saving calibration: {e}")
            return False

    def start_calibration(self):
        self.calibrating = True
        self.partial_calibration_mode = False
        self.calibration_complete = False
        self.current_point = 0
        self.calibration_data = []
        self.calibration_start_time = time.time()
        self.last_blink_time = time.time()
        self.stable_gaze_start_time = 0
        print("Starting ADVANCED calibration...")

    def start_partial_calibration(self, point_idx):
        if point_idx < 0 or point_idx >= len(self.points):
            print(f"Invalid point index: {point_idx}. Must be 0-{len(self.points) - 1}")
            return False
        self.calibrating = True
        self.partial_calibration_mode = True
        self.selected_point_idx = point_idx
        self.current_point = point_idx
        self.calibration_start_time = time.time()
        self.last_blink_time = time.time()
        self.stable_gaze_start_time = 0
        print(f"Starting partial calibration for point {point_idx + 1}...")
        return True

    def update(self):
        current_time = time.time()
        if current_time - self.last_blink_time > 0.5:
            self.blink_state = not self.blink_state
            self.last_blink_time = current_time
        return self.blink_state

    def get_current_point(self):
        if self.current_point < len(self.points):
            point = self.points[self.current_point]
            if len(point) == 4:
                x_norm, y_norm, name, _ = point
            else:
                x_norm, y_norm, name = point[:3]
            x = int(x_norm * self.screen_width)
            y = int(y_norm * self.screen_height)
            return (x, y, name)
        return None

    def update_auto_capture(self, gaze_x, gaze_y, image_width, image_height):
        if not self.calibrating or self.manual_mode:
            return False
        if gaze_x is None or gaze_y is None:
            self.stable_gaze_start_time = 0
            self.last_gaze_position = None
            return False
        current_point = self.get_current_point()
        if current_point is None:
            return False
        target_x, target_y, name = current_point
        distance = math.sqrt((gaze_x - target_x) ** 2 + (gaze_y - target_y) ** 2)
        max_distance = self.stability_threshold * min(image_width, image_height)
        if distance < max_distance:
            if self.stable_gaze_start_time == 0:
                self.stable_gaze_start_time = time.time()
                self.last_gaze_position = (gaze_x, gaze_y)
            else:
                elapsed = time.time() - self.stable_gaze_start_time
                if elapsed >= self.capture_delay:
                    self.stable_gaze_start_time = 0
                    return True
        else:
            self.stable_gaze_start_time = 0
            self.last_gaze_position = None
        return False

    def record_calibration_point(self, eye_data):
        if eye_data and self.current_point < len(self.points):
            left_x, left_y, right_x, right_y = eye_data
            point = self.points[self.current_point]
            if len(point) == 4:
                x_norm, y_norm, name, order = point
            else:
                x_norm, y_norm, name = point[:3]
            point_data = {
                "point_index": self.current_point,
                "point_name": name,
                "screen_x": int(x_norm * self.screen_width),
                "screen_y": int(y_norm * self.screen_height),
                "screen_x_norm": x_norm,
                "screen_y_norm": y_norm,
                "left_x": left_x,
                "left_y": left_y,
                "right_x": right_x,
                "right_y": right_y,
                "timestamp": time.time(),
            }
            if self.partial_calibration_mode:
                if (
                    hasattr(self, "area_calibration_mode")
                    and self.area_calibration_mode
                ):
                    self.get_next_area_point()
                    return True, True
                else:
                    self.calibrating = False
                    self.partial_calibration_mode = False
                    return True, True
            else:
                self.calibration_data.append(point_data)
                print(
                    f"Calibration point {self.current_point + 1}/{len(self.points)} recorded"
                )
                self.current_point += 1
                if self.current_point >= len(self.points):
                    result = self.finish_calibration()
                    return result, False
                return True, False
        return False, False

    def recalculate_model(self):
        try:
            if len(self.calibration_data) < len(self.points):
                print(
                    f"Need at least {len(self.points)} points, have {len(self.calibration_data)}"
                )
                return False
            print("Recalculating calibration model...")
            screen_x_norm = []
            screen_y_norm = []
            left_x_data = []
            left_y_data = []
            right_x_data = []
            right_y_data = []
            sorted_data = sorted(self.calibration_data, key=lambda x: x["point_index"])
            for point in sorted_data:
                screen_x_norm.append(point["screen_x_norm"])
                screen_y_norm.append(point["screen_y_norm"])
                left_x_data.append(point["left_x"])
                left_y_data.append(point["left_y"])
                right_x_data.append(point["right_x"])
                right_y_data.append(point["right_y"])
            screen_x_norm = np.array(screen_x_norm)
            screen_y_norm = np.array(screen_y_norm)
            left_x_data = np.array(left_x_data)
            left_y_data = np.array(left_y_data)
            right_x_data = np.array(right_x_data)
            right_y_data = np.array(right_y_data)
            self.left_x_mean = np.mean(left_x_data)
            self.left_y_mean = np.mean(left_y_data)
            self.right_x_mean = np.mean(right_x_data)
            self.right_y_mean = np.mean(right_y_data)
            self.left_x_range = np.max(left_x_data) - np.min(left_x_data)
            self.left_y_range = np.max(left_y_data) - np.min(left_y_data)
            self.right_x_range = np.max(right_x_data) - np.min(right_x_data)
            self.right_y_range = np.max(right_y_data) - np.min(right_y_data)
            left_x_norm = (left_x_data - self.left_x_mean) / max(
                self.left_x_range, 0.001
            )
            left_y_norm = (left_y_data - self.left_y_mean) / max(
                self.left_y_range, 0.001
            )
            right_x_norm = (right_x_data - self.right_x_mean) / max(
                self.right_x_range, 0.001
            )
            right_y_norm = (right_y_data - self.right_y_mean) / max(
                self.right_y_range, 0.001
            )
            X_left = self.create_polynomial_features(left_x_norm, left_y_norm, degree=2)
            X_right = self.create_polynomial_features(
                right_x_norm, right_y_norm, degree=2
            )
            self.left_x_coeffs = np.linalg.lstsq(X_left, screen_x_norm, rcond=None)[0]
            self.right_x_coeffs = np.linalg.lstsq(X_right, screen_x_norm, rcond=None)[0]
            self.left_y_coeffs = np.linalg.lstsq(X_left, screen_y_norm, rcond=None)[0]
            self.right_y_coeffs = np.linalg.lstsq(X_right, screen_y_norm, rcond=None)[0]
            self.calibration_complete = True
            self.save_calibration()
            return True
        except Exception as e:
            print(f"Error recalculating model: {e}")
            return False

    def finish_calibration(self):
        self.calibrating = False
        if len(self.calibration_data) >= len(self.points):
            print("Building ADVANCED calibration model...")
            success = self.recalculate_model()
            if success:
                print("ADVANCED calibration COMPLETE!")
                return True
        else:
            print("Calibration failed: not enough points collected")
            return False

    def create_polynomial_features(self, x, y, degree=2):
        features = []
        for i in range(len(x)):
            row = [1.0]
            row.append(x[i])
            row.append(y[i])
            if degree >= 2:
                row.append(x[i] ** 2)
                row.append(y[i] ** 2)
                row.append(x[i] * y[i])
            features.append(row)
        return np.array(features)

    def apply_calibration(self, eye_data, width, height):
        if not self.calibration_complete:
            return None, None
        try:
            if len(eye_data) >= 4:
                left_x, left_y, right_x, right_y = eye_data
                left_x_norm = (left_x - self.left_x_mean) / max(
                    self.left_x_range, 0.001
                )
                left_y_norm = (left_y - self.left_y_mean) / max(
                    self.left_y_range, 0.001
                )
                right_x_norm = (right_x - self.right_x_mean) / max(
                    self.right_x_range, 0.001
                )
                right_y_norm = (right_y - self.right_y_mean) / max(
                    self.right_y_range, 0.001
                )
                features_left = self.create_polynomial_features(
                    np.array([left_x_norm]), np.array([left_y_norm]), degree=2
                )[0]
                features_right = self.create_polynomial_features(
                    np.array([right_x_norm]), np.array([right_y_norm]), degree=2
                )[0]
                screen_x_norm_left = np.dot(features_left, self.left_x_coeffs)
                screen_y_norm_left = np.dot(features_left, self.left_y_coeffs)
                screen_x_norm_right = np.dot(features_right, self.right_x_coeffs)
                screen_y_norm_right = np.dot(features_right, self.right_y_coeffs)
                if EYE_WEIGHTS_ENABLED and hasattr(self, "left_eye_weight"):
                    screen_x_norm = (
                        screen_x_norm_left * self.left_eye_weight
                        + screen_x_norm_right * self.right_eye_weight
                    )
                    screen_y_norm = (
                        screen_y_norm_left * self.left_eye_weight
                        + screen_y_norm_right * self.right_eye_weight
                    )
                else:
                    screen_x_norm = (screen_x_norm_left + screen_x_norm_right) / 2
                    screen_y_norm = (screen_y_norm_left + screen_y_norm_right) / 2
                screen_x = int(screen_x_norm * width)
                screen_y = int(screen_y_norm * height)
                screen_x = max(0, min(width - 1, screen_x))
                screen_y = max(0, min(height - 1, screen_y))
                return screen_x, screen_y
        except Exception as e:
            print(f"Error applying calibration: {e}")
        return None, None

    def reset_calibration(self):
        self.calibration_complete = False
        self.calibration_data = []
        self.calibrating = False
        self.partial_calibration_mode = False
        self.current_point = 0
        self.stable_gaze_start_time = 0
        print("Eye calibration reset")

    def toggle_capture_mode(self):
        self.manual_mode = not self.manual_mode
        mode_text = "MANUAL" if self.manual_mode else "AUTO"
        print(f"Capture mode switched to: {mode_text} (press SPACE to capture)")
        return self.manual_mode

    def draw_calibration_points(self, image, draw_all=False):
        h, w = image.shape[:2]
        if draw_all or self.calibrating:
            points_2d = []
            for point in self.points:
                if len(point) == 4:
                    x_norm, y_norm, _, _ = point
                else:
                    x_norm, y_norm, _ = point[:3]
                points_2d.append((int(x_norm * w), int(y_norm * h)))
            for i in range(len(points_2d) - 1):
                cv2.line(image, points_2d[i], points_2d[i + 1], (80, 100, 150), 2)
            if len(points_2d) > 1:
                cv2.line(image, points_2d[-1], points_2d[0], (80, 100, 150), 2)
        for i, point in enumerate(self.points):
            if len(point) == 4:
                x_norm, y_norm, name, _ = point
            else:
                x_norm, y_norm, name = point[:3]
            x = int(x_norm * w)
            y = int(y_norm * h)
            if self.calibrating and i == self.current_point:
                if self.blink_state:
                    color = (0, 255, 0)
                    radius = 28
                    thickness = -1
                else:
                    color = (0, 200, 0)
                    radius = 24
                    thickness = -1
                if not self.manual_mode and self.stable_gaze_start_time > 0:
                    elapsed = time.time() - self.stable_gaze_start_time
                    progress = min(1.0, elapsed / self.capture_delay)
                    angle_end = int(360 * progress)
                    cv2.ellipse(
                        image,
                        (x, y),
                        (radius + 8, radius + 8),
                        0,
                        -90,
                        angle_end - 90,
                        (0, 255, 255),
                        4,
                    )
            elif i < self.current_point:
                color = (0, 255, 0)
                radius = 18
                thickness = -1
            else:
                color = (80, 80, 80)
                radius = 15
                thickness = -1
            cv2.circle(image, (x, y), radius, color, thickness)
            cv2.circle(image, (x, y), radius + 2, (255, 255, 255), 2)
            font_scale = 0.5 if len(self.points) <= 16 else 0.4
            cv2.putText(
                image,
                str(i + 1),
                (x - 8, y + 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (0, 0, 0),
                2,
            )
            cv2.putText(
                image,
                str(i + 1),
                (x - 8, y + 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 255, 255),
                1,
            )
            if i == self.current_point or (i < 5) or (i > len(self.points) - 4):
                text_size = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)[0]
                cv2.putText(
                    image,
                    name,
                    (x - text_size[0] // 2, y - 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.35,
                    (200, 200, 200),
                    1,
                )
        return image

    def draw_auto_capture_status(self, image):
        if not self.calibrating or self.manual_mode:
            return image
        h, w = image.shape[:2]
        status_color = (
            (0, 255, 0) if self.stable_gaze_start_time > 0 else (100, 100, 100)
        )
        status_text = "AUTO-CAPTURE: ACTIVE"
        cv2.putText(
            image,
            status_text,
            (w - 250, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            status_color,
            2,
        )
        if self.stable_gaze_start_time > 0:
            elapsed = time.time() - self.stable_gaze_start_time
            progress = min(1.0, elapsed / self.capture_delay)
            bar_width = 200
            bar_x = w - 250
            bar_y = 45
            cv2.rectangle(
                image, (bar_x, bar_y), (bar_x + bar_width, bar_y + 10), (50, 50, 50), -1
            )
            cv2.rectangle(
                image,
                (bar_x, bar_y),
                (bar_x + int(bar_width * progress), bar_y + 10),
                (0, 255, 0),
                -1,
            )
            cv2.putText(
                image,
                f"Fixing gaze: {int(progress * 100)}%",
                (bar_x, bar_y - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (200, 200, 200),
                1,
            )
        mode_text = (
            "MANUAL (press SPACE)" if self.manual_mode else "AUTO (look at point)"
        )
        cv2.putText(
            image,
            f"Mode: {mode_text} | M to toggle",
            (10, h - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (150, 150, 150),
            1,
        )
        return image

    def is_point_clicked(self, x, y, image_width, image_height):
        for i, point in enumerate(self.points):
            if len(point) == 4:
                x_norm, y_norm, name, _ = point
            else:
                x_norm, y_norm, name = point[:3]
            point_x = int(x_norm * image_width)
            point_y = int(y_norm * image_height)
            distance = math.sqrt((x - point_x) ** 2 + (y - point_y) ** 2)
            if distance <= 30:
                return i
        return -1

    def update_auto_capture_raw(self, gaze_x, gaze_y, image_width, image_height):
        if not self.calibrating or self.manual_mode:
            return False
        if gaze_x is None or gaze_y is None:
            self.stable_gaze_start_time = 0
            return False
        current_point = self.get_current_point()
        if current_point is None:
            return False
        target_x, target_y, name = current_point
        distance = math.sqrt((gaze_x - target_x) ** 2 + (gaze_y - target_y) ** 2)
        max_distance = 50
        if distance < max_distance:
            if self.stable_gaze_start_time == 0:
                self.stable_gaze_start_time = time.time()
                print(f"  Fixing gaze on {name}... distance={int(distance)}px")
            else:
                elapsed = time.time() - self.stable_gaze_start_time
                if elapsed >= self.capture_delay:
                    print(f"  вњ“ Captured! (elapsed={elapsed:.1f}s)")
                    self.stable_gaze_start_time = 0
                    return True
        else:
            if self.stable_gaze_start_time != 0:
                print(f"  Gaze moved away from {name}, distance={int(distance)}px")
            self.stable_gaze_start_time = 0
        return False

    def update_auto_capture_pupil(self, eye_data, image_width, image_height):
        if not self.calibrating or self.manual_mode:
            return False
        if eye_data is None:
            self.stable_gaze_start_time = 0
            self.eye_data_buffer = []
            return False
        current_time = time.time()
        self.eye_data_buffer.append((current_time, eye_data))
        self.eye_data_buffer = [
            (t, data)
            for t, data in self.eye_data_buffer
            if current_time - t <= self.buffer_max_seconds
        ]
        if len(self.eye_data_buffer) < 5:
            self.stable_gaze_start_time = 0
            return False
        pupil_positions = []
        for _, (lx, ly, rx, ry) in self.eye_data_buffer:
            avg_norm_x = (lx + rx) / 2
            avg_norm_y = (ly + ry) / 2
            px = int(avg_norm_x * image_width)
            py = int(avg_norm_y * image_height)
            pupil_positions.append((px, py))
        avg_px = np.mean([p[0] for p in pupil_positions])
        avg_py = np.mean([p[1] for p in pupil_positions])
        max_deviation = 0
        for px, py in pupil_positions:
            dev = math.sqrt((px - avg_px) ** 2 + (py - avg_py) ** 2)
            max_deviation = max(max_deviation, dev)
        stability_threshold = self.stability_threshold_px
        if max_deviation < stability_threshold:
            if self.stable_gaze_start_time == 0:
                self.stable_gaze_start_time = current_time
                print(
                    f"  [Calib] Stable (dev={max_deviation:.1f}px), starting timer..."
                )
            else:
                elapsed = current_time - self.stable_gaze_start_time
                if elapsed >= self.capture_delay:
                    avg_left_x = np.mean([data[0] for _, data in self.eye_data_buffer])
                    avg_left_y = np.mean([data[1] for _, data in self.eye_data_buffer])
                    avg_right_x = np.mean([data[2] for _, data in self.eye_data_buffer])
                    avg_right_y = np.mean([data[3] for _, data in self.eye_data_buffer])
                    avg_eye_data = (avg_left_x, avg_left_y, avg_right_x, avg_right_y)
                    print(
                        f"  [Calib] вњ“ Captured after {elapsed:.1f}s (averaged over {len(self.eye_data_buffer)} frames)"
                    )
                    self.stable_gaze_start_time = 0
                    self.eye_data_buffer = []
                    self._pending_avg_eye_data = avg_eye_data
                    return True
        else:
            if self.stable_gaze_start_time != 0:
                print(
                    f"  [Calib] Unstable (dev={max_deviation:.1f}px > {stability_threshold}), resetting"
                )
            self.stable_gaze_start_time = 0
            self.eye_data_buffer = []
        return False

    def reset_stable_gaze(self):
        self.stable_gaze_start_time = 0
        self.last_gaze_position = None

    def start_area_calibration(self, area_name):
        area_indices = []
        for i, point in enumerate(self.points):
            if len(point) == 4:
                _, _, name, _ = point
            else:
                _, _, name = point[:3]
            name_lower = name.lower()
            if area_name == "left" and (
                "left" in name_lower or "middle-left" in name_lower
            ):
                area_indices.append(i)
            elif area_name == "right" and (
                "right" in name_lower or "middle-right" in name_lower
            ):
                area_indices.append(i)
            elif area_name == "top" and ("top" in name_lower or "up" in name_lower):
                area_indices.append(i)
            elif area_name == "bottom" and (
                "bottom" in name_lower or "down" in name_lower
            ):
                area_indices.append(i)
            elif area_name == "center" and ("center" in name_lower):
                area_indices.append(i)
        if not area_indices:
            print(f"No points found for area: {area_name}")
            return False
        self.area_calibration_indices = area_indices
        self.area_calibration_current_index = 0
        self.calibrating = True
        self.partial_calibration_mode = True
        self.area_calibration_mode = True
        self.current_point = area_indices[0]
        self.calibration_data = [
            data
            for data in self.calibration_data
            if data["point_index"] not in area_indices
        ]
        self.calibration_start_time = time.time()
        self.last_blink_time = time.time()
        self.stable_gaze_start_time = 0
        print(
            f"Starting area calibration for: {area_name} ({len(area_indices)} points)"
        )
        return True

    def get_next_area_point(self):
        if not hasattr(self, "area_calibration_mode") or not self.area_calibration_mode:
            return False
        self.area_calibration_current_index += 1
        if self.area_calibration_current_index >= len(self.area_calibration_indices):
            self.area_calibration_mode = False
            self.partial_calibration_mode = False
            self.calibrating = False
            self.recalculate_model()
            print("Area calibration complete!")
            return False
        else:
            self.current_point = self.area_calibration_indices[
                self.area_calibration_current_index
            ]
            self.stable_gaze_start_time = 0
            print(f"Next point for area: {self.current_point + 1}")
            return True

    def calculate_eye_weights(self):
        if not self.calibration_complete or len(self.calibration_data) < 5:
            return 0.5, 0.5
        left_x_stability = []
        left_y_stability = []
        right_x_stability = []
        right_y_stability = []
        for point in self.calibration_data:
            screen_x_norm = point["screen_x_norm"]
            screen_y_norm = point["screen_y_norm"]
            left_x = point["left_x"]
            left_y = point["left_y"]
            right_x = point["right_x"]
            right_y = point["right_y"]
            left_x_stability.append(abs(left_x - screen_x_norm))
            left_y_stability.append(abs(left_y - screen_y_norm))
            right_x_stability.append(abs(right_x - screen_x_norm))
            right_y_stability.append(abs(right_y - screen_y_norm))
        left_error = np.mean(left_x_stability + left_y_stability)
        right_error = np.mean(right_x_stability + right_y_stability)
        if left_error + right_error > 0:
            left_raw_weight = 1.0 / (left_error + 0.01)
            right_raw_weight = 1.0 / (right_error + 0.01)
        else:
            left_raw_weight = 1.0
            right_raw_weight = 1.0
        total = left_raw_weight + right_raw_weight
        if total > 0:
            left_weight = left_raw_weight / total
            right_weight = right_raw_weight / total
        else:
            left_weight = 0.5
            right_weight = 0.5
        left_weight = max(EYE_WEIGHTS_MIN, min(EYE_WEIGHTS_MAX, left_weight))
        right_weight = max(EYE_WEIGHTS_MIN, min(EYE_WEIGHTS_MAX, right_weight))
        total = left_weight + right_weight
        left_weight = left_weight / total
        right_weight = right_weight / total
        self.left_eye_weight = left_weight
        self.right_eye_weight = right_weight
        print(
            f"вњ“ Eye weights calculated: Left={left_weight:.3f}, Right={right_weight:.3f}"
        )
        return left_weight, right_weight


def initialize_heatmap():
    global heatmap_data
    heatmap_data = {
        "grid_cols": GRID_COLS,
        "grid_rows": GRID_ROWS,
        "total_segments": GRID_COLS * GRID_ROWS,
        "segment_times": [0.0] * (GRID_COLS * GRID_ROWS),
        "start_time": 0,
        "total_time": 0,
        "current_segment": None,
        "segment_entries": [0] * (GRID_COLS * GRID_ROWS),
    }


def get_grid_segment(x, y, width, height):
    if x < 0 or x >= width or y < 0 or y >= height:
        return None
    col = int(x / width * GRID_COLS)
    row = int(y / height * GRID_ROWS)
    col = min(col, GRID_COLS - 1)
    row = min(row, GRID_ROWS - 1)
    return row * GRID_COLS + col


def update_heatmap(segment_idx, current_time):
    global heatmap_data, last_grid_update_time
    if segment_idx is None or heatmap_data is None:
        return
    if current_time - last_grid_update_time < GRID_UPDATE_INTERVAL:
        return
    last_grid_update_time = current_time
    if heatmap_data["current_segment"] != segment_idx:
        heatmap_data["current_segment"] = segment_idx
        heatmap_data["segment_entries"][segment_idx] += 1
    heatmap_data["segment_times"][segment_idx] += GRID_UPDATE_INTERVAL
    heatmap_data["total_time"] = current_time - heatmap_data["start_time"]


def are_eyes_visible(face_landmarks):
    try:
        if len(face_landmarks.landmark) < max(max(LEFT_IRIS), max(RIGHT_IRIS)):
            return False
        return True
    except Exception:
        return False


def get_eye_bounds(eye_points, mesh_points):
    try:
        x_coords = [mesh_points[idx][0] for idx in eye_points]
        y_coords = [mesh_points[idx][1] for idx in eye_points]
        return min(x_coords), max(x_coords), min(y_coords), max(y_coords)
    except Exception:
        return 0, 1, 0, 1


def calculate_pupil_position(iris_points, eye_points, mesh_points):
    try:
        if len(iris_points) == 0 or len(eye_points) == 0:
            return None, None
        pupil_center = np.mean(iris_points, axis=0)
        eye_left, eye_right, eye_top, eye_bottom = get_eye_bounds(
            eye_points, mesh_points
        )
        if (eye_right - eye_left) == 0 or (eye_bottom - eye_top) == 0:
            return None, None
        x_rel = (pupil_center[0] - eye_left) / (eye_right - eye_left)
        y_rel = (pupil_center[1] - eye_top) / (eye_bottom - eye_top)
        x_rel = max(0.0, min(1.0, x_rel))
        y_rel = max(0.0, min(1.0, y_rel))
        return x_rel, y_rel
    except Exception:
        return None, None


def calibrate_eye_position(face_landmarks, width, height):
    global calibration_points
    try:
        h, w = height, width
        if len(face_landmarks.landmark) < max(
            max(LEFT_IRIS), max(RIGHT_IRIS), max(LEFT_EYE), max(RIGHT_EYE)
        ):
            return False
        mesh_points = np.array(
            [np.array([p.x * w, p.y * h]) for p in face_landmarks.landmark]
        )
        left_iris_points = mesh_points[LEFT_IRIS]
        right_iris_points = mesh_points[RIGHT_IRIS]
        left_x, left_y = calculate_pupil_position(
            left_iris_points, LEFT_EYE, mesh_points
        )
        right_x, right_y = calculate_pupil_position(
            right_iris_points, RIGHT_EYE, mesh_points
        )
        if left_x is None or right_x is None:
            return False
        calibration_points = {
            "left_eye": (left_x, left_y),
            "right_eye": (right_x, right_y),
            "timestamp": time.time(),
        }
        return True
    except Exception:
        return False


def map_eye_to_screen(eye_x, eye_y, screen_width, screen_height):
    limited_x = max(-EYE_MOVEMENT_RANGE_X, min(EYE_MOVEMENT_RANGE_X, eye_x))
    limited_y = max(-EYE_MOVEMENT_RANGE_Y, min(EYE_MOVEMENT_RANGE_Y, eye_y))
    screen_x = int((limited_x / (EYE_MOVEMENT_RANGE_X * 2) + 0.5) * screen_width)
    screen_y = int((limited_y / (EYE_MOVEMENT_RANGE_Y * 2) + 0.5) * screen_height)
    return screen_x, screen_y


def get_eye_data_for_calibration(face_landmarks, width, height):
    try:
        if not are_eyes_visible(face_landmarks):
            return None
        h, w = height, width
        mesh_points = np.array(
            [np.array([p.x * w, p.y * h]) for p in face_landmarks.landmark]
        )
        left_iris_points = mesh_points[LEFT_IRIS]
        right_iris_points = mesh_points[RIGHT_IRIS]
        left_x, left_y = calculate_pupil_position(
            left_iris_points, LEFT_EYE, mesh_points
        )
        right_x, right_y = calculate_pupil_position(
            right_iris_points, RIGHT_EYE, mesh_points
        )
        if left_x is None or right_x is None:
            return None
        return (left_x, left_y, right_x, right_y)
    except Exception:
        return None


def calculate_gaze_position(
    face_landmarks,
    width,
    height,
    calibrator=None,
    head_tracker=None,
    hybrid_tracker=None,
):
    global eye_calibrated, last_eye_position, calibration_points, sensitivity, smooth_factor
    global gaze_smoother, GAZE_SMOOTHING_ENABLED
    try:
        if not are_eyes_visible(face_landmarks):
            return None, None
        h, w = height, width
        mesh_points = np.array(
            [np.array([p.x * w, p.y * h]) for p in face_landmarks.landmark]
        )
        left_iris_points = mesh_points[LEFT_IRIS]
        right_iris_points = mesh_points[RIGHT_IRIS]
        left_x, left_y = calculate_pupil_position(
            left_iris_points, LEFT_EYE, mesh_points
        )
        right_x, right_y = calculate_pupil_position(
            right_iris_points, RIGHT_EYE, mesh_points
        )
        if left_x is None or right_x is None:
            return None, None
        raw_gaze_x = (left_x + right_x) / 2
        raw_gaze_y = (left_y + right_y) / 2
        eye_x = int(raw_gaze_x * width)
        eye_y = int(raw_gaze_y * height)
        if calibrator and calibrator.calibration_complete:
            eye_data = (left_x, left_y, right_x, right_y)
            calib_x, calib_y = calibrator.apply_calibration(eye_data, width, height)
            if calib_x is not None:
                eye_x, eye_y = calib_x, calib_y
        if EDGE_COMPENSATION_ENABLED:
            original_x, original_y = eye_x, eye_y
            x_norm = eye_x / width
            y_norm = eye_y / height
            if y_norm > BOTTOM_COMPENSATION_START:
                y_offset = (
                    eye_y - height * BOTTOM_COMPENSATION_START
                ) * BOTTOM_COMPENSATION_FACTOR
                eye_y = int(height * BOTTOM_COMPENSATION_START + y_offset)
                if y_norm > BOTTOM_CORNER_START:
                    y_offset = (
                        eye_y - height * BOTTOM_CORNER_START
                    ) * BOTTOM_CORNER_FACTOR
                    eye_y = int(height * BOTTOM_CORNER_START + y_offset)
            if y_norm < TOP_COMPENSATION_START:
                y_offset = (
                    eye_y - height * TOP_COMPENSATION_START
                ) * TOP_COMPENSATION_FACTOR
                eye_y = int(height * TOP_COMPENSATION_START + y_offset)
                if y_norm < TOP_CORNER_START:
                    y_offset = (eye_y - height * TOP_CORNER_START) * TOP_CORNER_FACTOR
                    eye_y = int(height * TOP_CORNER_START + y_offset)
            if x_norm < SIDE_COMPENSATION_START:
                x_offset = (
                    eye_x - width * SIDE_COMPENSATION_START
                ) * SIDE_COMPENSATION_FACTOR
                eye_x = int(width * SIDE_COMPENSATION_START + x_offset)
                if x_norm < SIDE_CORNER_START:
                    x_offset = (eye_x - width * SIDE_CORNER_START) * SIDE_CORNER_FACTOR
                    eye_x = int(width * SIDE_CORNER_START + x_offset)
            elif x_norm > (1 - SIDE_COMPENSATION_START):
                x_offset = (
                    eye_x - width * (1 - SIDE_COMPENSATION_START)
                ) * SIDE_COMPENSATION_FACTOR
                eye_x = int(width * (1 - SIDE_COMPENSATION_START) + x_offset)
                if x_norm > (1 - SIDE_CORNER_START):
                    x_offset = (
                        eye_x - width * (1 - SIDE_CORNER_START)
                    ) * SIDE_CORNER_FACTOR
                    eye_x = int(width * (1 - SIDE_CORNER_START) + x_offset)
            in_corner_x = (x_norm < 0.25) or (x_norm > 0.75)
            in_corner_y = (y_norm < 0.25) or (y_norm > 0.75)
            if in_corner_x and in_corner_y:
                corner_boost = 1.2
                target_x = width * (0.05 if x_norm < 0.5 else 0.95)
                target_y = height * (0.05 if y_norm < 0.5 else 0.95)
                eye_x = int(
                    eye_x * (1 - corner_boost * 0.3) + target_x * corner_boost * 0.3
                )
                eye_y = int(
                    eye_y * (1 - corner_boost * 0.3) + target_y * corner_boost * 0.3
                )
            eye_x = max(0, min(width - 1, eye_x))
            eye_y = max(0, min(height - 1, eye_y))
        if GAZE_SMOOTHING_ENABLED and gaze_smoother:
            eye_x, eye_y = gaze_smoother.get_smoothed(eye_x, eye_y)
        if (
            hybrid_tracker is not None
            and head_tracker is not None
            and head_tracker.head_calibrated
        ):
            yaw, pitch, roll = (
                head_tracker.last_yaw,
                head_tracker.last_pitch,
                head_tracker.last_roll,
            )
            final_x, final_y = hybrid_tracker.update(eye_x, eye_y, yaw, pitch)
            return final_x, final_y
        return eye_x, eye_y
    except Exception as e:
        print(f"Error calculating gaze position: {e}")
        return None, None


class HeadCalibrationState:
    def __init__(self):
        self.active = False
        self.step = 0
        self.step_start_time = 0
        self.step_duration = 3
        self.steps = [
            {
                "name": "CENTER",
                "instruction": "Look straight at the CENTER point",
                "direction": "center",
            },
            {
                "name": "LEFT",
                "instruction": "Slowly turn your head LEFT",
                "direction": "left",
            },
            {
                "name": "RIGHT",
                "instruction": "Slowly turn your head RIGHT",
                "direction": "right",
            },
            {"name": "UP", "instruction": "Slowly look UP", "direction": "up"},
            {"name": "DOWN", "instruction": "Slowly look DOWN", "direction": "down"},
        ]
        self.collected_data = {
            "center": [],
            "left": [],
            "right": [],
            "up": [],
            "down": [],
        }
        self.calibration_complete = False

    def start(self):
        self.active = True
        self.step = 0
        self.step_start_time = time.time()
        self.collected_data = {k: [] for k in self.collected_data}
        self.calibration_complete = False
        print("\n=== HEAD TRACKING CALIBRATION ===")
        print(self.steps[0]["instruction"])

    def update(self, yaw, pitch, head_tracker, hybrid_tracker):
        if not self.active:
            return False
        current_time = time.time()
        elapsed = current_time - self.step_start_time
        if elapsed < self.step_duration:
            direction = self.steps[self.step]["direction"]
            self.collected_data[direction].append((yaw, pitch))
            return False
        self.step += 1
        if self.step >= len(self.steps):
            self.finish(head_tracker, hybrid_tracker)
            self.active = False
            self.calibration_complete = True
            return True
        else:
            self.step_start_time = current_time
            print(self.steps[self.step]["instruction"])
            return False

    def finish(self, head_tracker, hybrid_tracker):
        print("\nProcessing calibration data...")
        center_yaw = (
            np.mean([p[0] for p in self.collected_data["center"]])
            if self.collected_data["center"]
            else 0
        )
        center_pitch = (
            np.mean([p[1] for p in self.collected_data["center"]])
            if self.collected_data["center"]
            else 0
        )
        left_yaw = (
            np.mean([p[0] for p in self.collected_data["left"]])
            if self.collected_data["left"]
            else center_yaw
        )
        right_yaw = (
            np.mean([p[0] for p in self.collected_data["right"]])
            if self.collected_data["right"]
            else center_yaw
        )
        up_pitch = (
            np.mean([p[1] for p in self.collected_data["up"]])
            if self.collected_data["up"]
            else center_pitch
        )
        down_pitch = (
            np.mean([p[1] for p in self.collected_data["down"]])
            if self.collected_data["down"]
            else center_pitch
        )
        yaw_range = max(abs(left_yaw - center_yaw), abs(right_yaw - center_yaw))
        pitch_range = max(abs(up_pitch - center_pitch), abs(down_pitch - center_pitch))
        head_tracker.calibrated_neutral_yaw = center_yaw
        head_tracker.calibrated_neutral_pitch = center_pitch
        head_tracker.head_calibrated = True
        screen_width, screen_height = (
            hybrid_tracker.screen_width,
            hybrid_tracker.screen_height,
        )
        hybrid_tracker.head_calibration["center_x"] = screen_width // 2
        hybrid_tracker.head_calibration["center_y"] = screen_height // 2
        hybrid_tracker.head_calibration["range_x"] = int(yaw_range * screen_width * 1.5)
        hybrid_tracker.head_calibration["range_y"] = int(
            pitch_range * screen_height * 1.5
        )
        hybrid_tracker.head_calibration["calibrated"] = True
        print(f" Head tracking calibrated!")
        print(
            f"  Yaw range: {yaw_range:.3f} -> {hybrid_tracker.head_calibration['range_x']}px"
        )
        print(
            f"  Pitch range: {pitch_range:.3f} -> {hybrid_tracker.head_calibration['range_y']}px"
        )

    def draw(self, image):
        if not self.active:
            return image
        h, w = image.shape[:2]
        center_x = w // 2
        center_y = h // 2
        overlay = image.copy()
        cv2.rectangle(overlay, (0, h - 120), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, image, 0.3, 0, image)
        elapsed = time.time() - self.step_start_time
        pulse = int(15 + 5 * np.sin(elapsed * 10))
        current_direction = self.steps[self.step]["direction"]
        if current_direction == "center":
            point_color = (0, 255, 0)
            outer_color = (0, 200, 0)
        elif current_direction == "left":
            point_color = (0, 100, 255)
            outer_color = (0, 50, 200)
        elif current_direction == "right":
            point_color = (0, 100, 255)
            outer_color = (0, 50, 200)
        elif current_direction == "up":
            point_color = (0, 255, 255)
            outer_color = (0, 200, 200)
        else:
            point_color = (255, 100, 0)
            outer_color = (200, 50, 0)
        cv2.circle(image, (center_x, center_y), pulse + 10, outer_color, 3)
        cv2.circle(image, (center_x, center_y), pulse, point_color, -1)
        cv2.circle(image, (center_x, center_y), pulse + 2, (255, 255, 255), 2)
        cv2.line(
            image,
            (center_x - 30, center_y),
            (center_x - 15, center_y),
            (255, 255, 255),
            2,
        )
        cv2.line(
            image,
            (center_x + 15, center_y),
            (center_x + 30, center_y),
            (255, 255, 255),
            2,
        )
        cv2.line(
            image,
            (center_x, center_y - 30),
            (center_x, center_y - 15),
            (255, 255, 255),
            2,
        )
        cv2.line(
            image,
            (center_x, center_y + 15),
            (center_x, center_y + 30),
            (255, 255, 255),
            2,
        )
        step_info = self.steps[self.step]
        instruction_text = step_info["instruction"]
        font_scale = 0.7
        text_size = cv2.getTextSize(
            instruction_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2
        )[0]
        text_x = (w - text_size[0]) // 2
        text_y = h - 80
        cv2.rectangle(
            image,
            (text_x - 10, text_y - 30),
            (text_x + text_size[0] + 10, text_y + 10),
            (0, 0, 0),
            -1,
        )
        cv2.rectangle(
            image,
            (text_x - 10, text_y - 30),
            (text_x + text_size[0] + 10, text_y + 10),
            point_color,
            2,
        )
        cv2.putText(
            image,
            instruction_text,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            2,
        )
        arrow_color = (0, 255, 255)
        arrow_size = 50
        if current_direction == "left":
            cv2.arrowedLine(
                image,
                (center_x - 80, center_y),
                (center_x - 150, center_y),
                arrow_color,
                5,
                cv2.LINE_AA,
                0,
                0.5,
            )
        elif current_direction == "right":
            cv2.arrowedLine(
                image,
                (center_x + 80, center_y),
                (center_x + 150, center_y),
                arrow_color,
                5,
                cv2.LINE_AA,
                0,
                0.5,
            )
        elif current_direction == "up":
            cv2.arrowedLine(
                image,
                (center_x, center_y - 80),
                (center_x, center_y - 150),
                arrow_color,
                5,
                cv2.LINE_AA,
                0,
                0.5,
            )
        elif current_direction == "down":
            cv2.arrowedLine(
                image,
                (center_x, center_y + 80),
                (center_x, center_y + 150),
                arrow_color,
                5,
                cv2.LINE_AA,
                0,
                0.5,
            )
        elapsed = time.time() - self.step_start_time
        progress = min(1.0, elapsed / self.step_duration)
        bar_width = int(w * 0.6)
        bar_x = (w - bar_width) // 2
        bar_y = h - 30
        cv2.rectangle(
            image, (bar_x, bar_y), (bar_x + bar_width, bar_y + 15), (50, 50, 50), -1
        )
        cv2.rectangle(
            image,
            (bar_x, bar_y),
            (bar_x + int(bar_width * progress), bar_y + 15),
            (0, 255, 0),
            -1,
        )
        cv2.rectangle(
            image, (bar_x, bar_y), (bar_x + bar_width, bar_y + 15), (255, 255, 255), 2
        )
        step_text = f"Step {self.step + 1}/{len(self.steps)}: {step_info['name']}"
        cv2.putText(
            image,
            step_text,
            (bar_x, bar_y - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            point_color,
            1,
        )
        tips_y = h - 110
        cv2.putText(
            image,
            "Keep your eyes on the center point while turning your head",
            (10, tips_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (150, 150, 150),
            1,
        )
        return image


head_calibration_state = HeadCalibrationState()


def draw_heatmap_grid(image, width, height):
    global heatmap_data
    if heatmap_data is None:
        return image
    max_time = (
        max(heatmap_data["segment_times"]) if heatmap_data["segment_times"] else 1.0
    )
    for row in range(GRID_ROWS):
        for col in range(GRID_COLS):
            segment_idx = row * GRID_COLS + col
            x1 = int(col * width / GRID_COLS)
            y1 = int(row * height / GRID_ROWS)
            x2 = int((col + 1) * width / GRID_COLS)
            y2 = int((row + 1) * height / GRID_ROWS)
            if max_time > 0:
                normalized_time = heatmap_data["segment_times"][segment_idx] / max_time
            else:
                normalized_time = 0
            color_idx = min(
                int(normalized_time * (len(HEATMAP_COLORS) - 1)),
                len(HEATMAP_COLORS) - 1,
            )
            color = HEATMAP_COLORS[color_idx]
            overlay = image.copy()
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
            cv2.addWeighted(overlay, 0.3, image, 0.7, 0, image)
            cv2.rectangle(image, (x1, y1), (x2, y2), (200, 200, 200), 1)
            if heatmap_data["segment_times"][segment_idx] > 0:
                time_text = f"{heatmap_data['segment_times'][segment_idx]:.1f}s"
                font_scale = 0.4
                text_size = cv2.getTextSize(
                    time_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1
                )[0]
                text_x = x1 + (x2 - x1 - text_size[0]) // 2
                text_y = y1 + (y2 - y1 + text_size[1]) // 2
                cv2.putText(
                    image,
                    time_text,
                    (text_x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    (255, 255, 255),
                    1,
                )
    return image


def save_heatmap_data():
    global heatmap_data
    if heatmap_data is None:
        print("No heatmap data to save")
        return False
    try:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"heatmap_data_{timestamp}.json"
        save_data = {
            "timestamp": timestamp,
            "grid_cols": heatmap_data["grid_cols"],
            "grid_rows": heatmap_data["grid_rows"],
            "total_time_seconds": heatmap_data["total_time"],
            "segment_times": heatmap_data["segment_times"],
            "segment_entries": heatmap_data["segment_entries"],
            "average_time_per_segment": [
                t / max(e, 1)
                for t, e in zip(
                    heatmap_data["segment_times"], heatmap_data["segment_entries"]
                )
            ],
        }
        return save_json_data(filename, save_data)
    except Exception as e:
        print(f"Error saving heatmap data: {e}")
        return False


def draw_eye_landmarks(image, face_landmarks):
    try:
        if not are_eyes_visible(face_landmarks):
            return image
        h, w = image.shape[:2]
        mesh_points = np.array(
            [
                np.array([p.x * w, p.y * h]).astype(np.int32)
                for p in face_landmarks.landmark
            ]
        )
        for idx in LEFT_IRIS:
            if idx < len(mesh_points):
                cv2.circle(image, tuple(mesh_points[idx]), 3, (0, 255, 0), -1)
        for idx in RIGHT_IRIS:
            if idx < len(mesh_points):
                cv2.circle(image, tuple(mesh_points[idx]), 3, (0, 255, 0), -1)
        for idx in LEFT_EYE:
            if idx < len(mesh_points):
                cv2.circle(image, tuple(mesh_points[idx]), 1, (0, 0, 255), -1)
        for idx in RIGHT_EYE:
            if idx < len(mesh_points):
                cv2.circle(image, tuple(mesh_points[idx]), 1, (0, 0, 255), -1)
    except Exception:
        pass
    return image


def draw_face_triangle(image, face_landmarks, head_tracker=None):
    try:
        h, w = image.shape[:2]
        left_brow = face_landmarks.landmark[LEFT_EYEBROW_INNER]
        right_brow = face_landmarks.landmark[RIGHT_EYEBROW_INNER]
        nose = face_landmarks.landmark[NOSE_TIP]
        chin = face_landmarks.landmark[CHIN]
        left_brow_pt = (int(left_brow.x * w), int(left_brow.y * h))
        right_brow_pt = (int(right_brow.x * w), int(right_brow.y * h))
        nose_pt = (int(nose.x * w), int(nose.y * h))
        chin_pt = (int(chin.x * w), int(chin.y * h))
        cv2.polylines(
            image,
            [np.array([left_brow_pt, right_brow_pt, nose_pt])],
            isClosed=True,
            color=(0, 255, 255),
            thickness=2,
        )
        cv2.line(image, nose_pt, chin_pt, (255, 100, 0), 2)
        if head_tracker is not None and head_tracker.head_calibrated:
            yaw, pitch, roll = (
                head_tracker.last_yaw,
                head_tracker.last_pitch,
                head_tracker.last_roll,
            )
            cv2.putText(
                image,
                f"Yaw: {yaw:.2f}",
                (10, 180),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 200, 100),
                1,
            )
            cv2.putText(
                image,
                f"Pitch: {pitch:.2f}",
                (10, 200),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 200, 100),
                1,
            )
            cv2.putText(
                image,
                f"Roll: {roll:.2f}",
                (10, 220),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 200, 100),
                1,
            )
    except Exception:
        pass
    return image


def control_mouse_cursor(gaze_x, gaze_y, screen_width, screen_height):
    if gaze_x is None or gaze_y is None:
        return
    mouse_x_history.append(gaze_x)
    mouse_y_history.append(gaze_y)
    if len(mouse_x_history) > 0:
        smooth_x = int(np.mean(mouse_x_history))
        smooth_y = int(np.mean(mouse_y_history))
        monitor = get_monitors()[0]
        screen_x = int(smooth_x / screen_width * monitor.width)
        screen_y = int(smooth_y / screen_height * monitor.height)
        screen_x = max(0, min(monitor.width - 1, screen_x))
        screen_y = max(0, min(monitor.height - 1, screen_y))
        if DEAD_ZONE_ENABLED:
            center_x = monitor.width // 2
            center_y = monitor.height // 2
            screen_x, screen_y = dead_zone_filter.update(screen_x, screen_y)
        try:
            pyautogui.moveTo(screen_x, screen_y, duration=0.05)
        except Exception:
            pass


class HandControlPanel(ControlPanel):
    def __init__(self):
        super().__init__("HAND", (100, 255, 150))
        self.setup_buttons()

    def setup_buttons(self):
        self.buttons = {
            "MODE": {"label": "Heatmap Mode", "row": 0, "col": 0, "colspan": 2},
            "INV": {"label": "Inverse", "row": 1, "col": 0, "colspan": 2},
            "SPEED+": {"label": "Speed+", "row": 2, "col": 0},
            "SPEED-": {"label": "Speed-", "row": 2, "col": 1},
            "FULL": {"label": "Fullscreen", "row": 3, "col": 0, "colspan": 2},
            "H": {"label": "Hide", "row": 4, "col": 0},
            "ESC": {"label": "Exit", "row": 4, "col": 1},
        }
        self.active_buttons = self.buttons.copy()

    def update_buttons(self):
        self.active_buttons = self.buttons.copy()


class HeatmapControlPanel(ControlPanel):
    def __init__(self):
        super().__init__("HEATMAP", (255, 100, 200))
        self.setup_buttons()

    def setup_buttons(self):
        self.buttons = {
            "MODE": {"label": "Cursor Mode", "row": 0, "col": 0, "colspan": 2},
            "START": {"label": "Start/Stop", "row": 1, "col": 0, "colspan": 2},
            "CALIB": {"label": "Calibrate", "row": 2, "col": 0, "colspan": 2},
            "PARTIAL": {"label": "Partial Cal", "row": 3, "col": 0, "colspan": 2},
            "GAZE_INDICATOR": {
                "label": "Floating Gaze",
                "row": 4,
                "col": 0,
                "colspan": 2,
            },
            "HEATMAP_FLOAT": {
                "label": "Floating Heatmap",
                "row": 5,
                "col": 0,
                "colspan": 2,
            },
            "GRID+": {"label": "Grid+", "row": 6, "col": 0},
            "GRID-": {"label": "Grid-", "row": 6, "col": 1},
            "FULL": {"label": "Fullscreen", "row": 7, "col": 0, "colspan": 2},
            "SAVE": {"label": "Save Data", "row": 8, "col": 0, "colspan": 2},
            "H": {"label": "Hide", "row": 9, "col": 0},
            "ESC": {"label": "Exit", "row": 9, "col": 1},
        }
        self.active_buttons = self.buttons.copy()
        self.panel_height = 440

    def update_buttons(self):
        self.active_buttons = self.buttons.copy()

    def get_button_color(self, key_name, btn_data):
        if key_name == "GAZE_INDICATOR":
            return (255, 215, 0)
        return super().get_button_color(key_name, btn_data)


class CursorControlPanel(ControlPanel):
    def __init__(self):
        super().__init__("CURSOR", (100, 255, 100))
        self.setup_buttons()

    def setup_buttons(self):
        self.buttons = {
            "MODE": {"label": "Hand Mode", "row": 0, "col": 0, "colspan": 2},
            "CALIB": {"label": "Calibrate", "row": 1, "col": 0, "colspan": 2},
            "CALIB_HEAD": {"label": "Calibrate Head", "row": 2, "col": 0, "colspan": 2},
            "PARTIAL": {"label": "Partial Cal", "row": 3, "col": 0, "colspan": 2},
            "FULL": {"label": "Fullscreen", "row": 4, "col": 0, "colspan": 2},
            "H": {"label": "Hide", "row": 5, "col": 0},
            "ESC": {"label": "Exit", "row": 5, "col": 1},
        }
        self.active_buttons = self.buttons.copy()
        self.panel_height = 320

    def update_buttons(self):
        self.active_buttons = self.buttons.copy()


hands, draw_utils, face_mesh, pose, mp_pose = initialize_mediapipe()
primary_monitor = get_monitors()[0]
current_mode = "hand"
state = ControlState(mode=current_mode)
program_running = True
calibrator = AdvancedEyeCalibrator(TARGET_WIDTH, TARGET_HEIGHT)
head_tracker = HeadPoseTracker(smooth_factor=0.5)
hybrid_tracker = HybridGazeTracker(TARGET_WIDTH, TARGET_HEIGHT)
head_calibration_state = HeadCalibrationState()
partial_calibration_select_mode = False
space_key_pressed = False
gaze_smoother = GazeSmoother(window_size=GAZE_HISTORY_SIZE, smooth_factor=0.7)
initialize_heatmap()
hand_panel = HandControlPanel()
heatmap_panel = HeatmapControlPanel()
cursor_panel = CursorControlPanel()


def handle_control_button_press(button_name):
    global state, current_mode, hand_inverse, scroll_speed
    global heatmap_active, heatmap_start_time, heatmap_data, GRID_COLS, GRID_ROWS
    global calibrator, partial_calibration_select_mode, mouse_x_history, mouse_y_history
    global floating_gaze_indicator, floating_gaze_enabled, floating_heatmap_enabled
    global program_running
    print(f"Button pressed: {button_name}")
    if button_name == "MODE":
        if current_mode == "hand":
            current_mode = "heatmap"
        elif current_mode == "heatmap":
            current_mode = "cursor"
        else:
            current_mode = "hand"
        print(f"Switched to {current_mode.upper()} mode")
        mouse_x_history.clear()
        mouse_y_history.clear()
        if gaze_smoother:
            gaze_smoother.reset()
        if current_mode != "heatmap" and heatmap_active:
            heatmap_active = False
            print("Heatmap recording stopped")
    elif button_name == "CALIB_HEAD":
        head_tracker.reset_calibration()
        print(
            "Head calibration reset. Look straight and press B to calibrate, or use eye calibration with SPACE"
        )
        if (
            "face_results" in locals()
            and face_results
            and face_results.multi_face_landmarks
        ):
            for faceLms in face_results.multi_face_landmarks:
                head_tracker.calibrate_neutral_pose(
                    faceLms, image.shape[1], image.shape[0]
                )
    elif button_name == "INV" and current_mode == "hand":
        hand_inverse = not hand_inverse
        print(f"Hand inverse: {hand_inverse}")
    elif button_name == "SPEED+" and current_mode == "hand":
        scroll_speed = min(500, scroll_speed + 10)
        print(f"Scroll speed increased to: {scroll_speed}")
    elif button_name == "SPEED-" and current_mode == "hand":
        scroll_speed = max(10, scroll_speed - 10)
        print(f"Scroll speed decreased to: {scroll_speed}")
    elif button_name == "START" and current_mode == "heatmap":
        heatmap_active = not heatmap_active
        if heatmap_active:
            heatmap_start_time = time.time()
            if heatmap_data is not None:
                heatmap_data["start_time"] = heatmap_start_time
            print("Heatmap recording STARTED")
        else:
            print("Heatmap recording STOPPED")
            if heatmap_data is not None:
                heatmap_data["total_time"] = time.time() - heatmap_data["start_time"]
    elif button_name == "CALIB" and current_mode in ["heatmap", "cursor"]:
        calibrator.start_calibration()
        partial_calibration_select_mode = False
        gaze_smoother.reset()
        print("Starting ADVANCED 9-point calibration...")
    elif button_name == "PARTIAL" and current_mode in ["heatmap", "cursor"]:
        partial_calibration_select_mode = True
        print(
            "Partial calibration mode. Click on point or press 1-9 to select, ESC to cancel"
        )
    elif button_name == "GAZE_INDICATOR" and current_mode == "heatmap":
        if floating_gaze_indicator is None:
            monitor = get_monitors()[0]
            floating_gaze_indicator = FloatingGazeIndicator(
                monitor.width, monitor.height
            )
            floating_gaze_indicator.start()
            floating_gaze_indicator.show()
            floating_gaze_enabled = True
            print("вњ“ Floating gaze indicator started!")
        else:
            if floating_gaze_enabled:
                floating_gaze_indicator.hide()
                floating_gaze_enabled = False
                print("Floating gaze indicator hidden")
            else:
                floating_gaze_indicator.show()
                floating_gaze_enabled = True
                print("Floating gaze indicator shown")
    elif button_name == "HEATMAP_FLOAT" and current_mode == "heatmap":
        if floating_gaze_indicator is None:
            print("Please start Floating Gaze first!")
        else:
            if not floating_heatmap_enabled:
                floating_gaze_indicator.start_heatmap(GRID_COLS, GRID_ROWS)
                floating_heatmap_enabled = True
                print(
                    "вњ“ Floating heatmap started - see colored sectors above all windows!"
                )
            else:
                floating_gaze_indicator.stop_heatmap()
                floating_heatmap_enabled = False
                print("Floating heatmap stopped")
    elif button_name == "GRID+" and current_mode == "heatmap":
        GRID_COLS = min(10, GRID_COLS + 1)
        GRID_ROWS = min(10, GRID_ROWS + 1)
        initialize_heatmap()
        print(f"Grid size increased to {GRID_COLS}x{GRID_ROWS}")
    elif button_name == "GRID-" and current_mode == "heatmap":
        GRID_COLS = max(2, GRID_COLS - 1)
        GRID_ROWS = max(2, GRID_ROWS - 1)
        initialize_heatmap()
        print(f"Grid size decreased to {GRID_COLS}x{GRID_ROWS}")
    elif button_name == "FULL":
        state.toggle_fullscreen_window(WINDOW_NAME)
    elif button_name == "SAVE" and current_mode == "heatmap":
        if save_heatmap_data():
            print("Heatmap data saved successfully")
        else:
            print("Failed to save heatmap data")
    elif button_name == "H":
        state.toggle_panel()
    elif button_name == "ESC":
        print("Exiting program...")
        if state.mouse_pressed:
            if left_button_up():
                state.mouse_pressed = False
        program_running = False


def on_mouse(event, x, y, flags, param):
    global state, selected_point, hand_points, partial_calibration_select_mode, calibrator
    global current_mode, heatmap_panel, hand_panel, cursor_panel
    image = param[0] if param else None
    if event == cv2.EVENT_LBUTTONDOWN:
        current_panel = None
        if current_mode == "hand":
            current_panel = hand_panel
        elif current_mode == "heatmap":
            current_panel = heatmap_panel
        elif current_mode == "cursor":
            current_panel = cursor_panel
            if DEAD_ZONE_ENABLED and gaze_x is not None and gaze_y is not None:
                center_x = gaze_x
                center_y = gaze_y
                color = (
                    (100, 200, 100)
                    if dead_zone_filter.is_in_dead_zone
                    else (100, 100, 100)
                )
                cv2.circle(image, (center_x, center_y), DEAD_ZONE_RADIUS, color, 2)
                cv2.circle(image, (center_x, center_y), 3, (0, 255, 255), -1)
                if dead_zone_filter.is_in_dead_zone:
                    cv2.putText(
                        image,
                        "DEAD ZONE",
                        (10, 300),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 255),
                        1,
                    )
        if current_panel:
            if state.panel_visible:
                button_name, button_data = current_panel.get_button_at_position(
                    x, y, state.panel_visible
                )
                if button_name:
                    handle_control_button_press(button_name)
                    return
            else:
                if current_panel.show_button_rect:
                    btn_x, btn_y, btn_width, btn_height = current_panel.show_button_rect
                    if (
                        btn_x <= x <= btn_x + btn_width
                        and btn_y <= y <= btn_y + btn_height
                    ):
                        state.panel_visible = True
                        print("Control panel shown")
                        return
        if partial_calibration_select_mode and current_mode in ["heatmap", "cursor"]:
            if image is not None:
                point_idx = calibrator.is_point_clicked(
                    x, y, image.shape[1], image.shape[0]
                )
                if point_idx != -1:
                    print(f"Selected point {point_idx + 1} for recalibration")
                    if calibrator.start_partial_calibration(point_idx):
                        partial_calibration_select_mode = False
                    return
        if current_mode == "hand" and image is not None:
            height, width = image.shape[:2]
            x_norm = x / width
            y_norm = y / height
            for i, (px, py) in enumerate(hand_points):
                px_screen = int(px * width)
                py_screen = int(py * height)
                if (x - px_screen) ** 2 + (y - py_screen) ** 2 <= circle_radius**2:
                    selected_point = i
                    break
    elif (
        event == cv2.EVENT_MOUSEMOVE
        and selected_point is not None
        and current_mode == "hand"
    ):
        if image is not None:
            height, width = image.shape[:2]
            x_norm = x / width
            y_norm = y / height
            hand_points[selected_point] = (x_norm, y_norm)
    elif event == cv2.EVENT_LBUTTONUP and selected_point is not None:
        selected_point = None


cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WINDOW_NAME, TARGET_WIDTH, TARGET_HEIGHT)
# =========================
# MAIN RUNTIME LOOP
# =========================
while program_running:
    try:
        if is_control_window_closed():
            print("Window closed. Exiting program...")
            break
        window_minimized = is_control_window_minimized()
        success, image = cap.read()
        if not success:
            print("Error reading image from camera")
            break
        camera_frame_height, camera_frame_width = image.shape[:2]
        image = resize_image(image, TARGET_WIDTH, TARGET_HEIGHT)
        imageRGB = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        # =========================
        # GUI INPUT / WINDOW EVENTS
        # =========================
        cv2.setMouseCallback(WINDOW_NAME, on_mouse, param=[image])
        mode_colors = {
            "hand": (100, 255, 150),
            "heatmap": (255, 100, 200),
            "cursor": (100, 255, 100),
        }
        mode_color = mode_colors.get(current_mode, (255, 255, 255))
        draw_text(image, f"MODE: {current_mode.upper()}", (10, 30), mode_color)
        # =========================
        # HAND CONTROL BLOCK
        # =========================
        if current_mode == "hand":
            hand_results = hands.process(imageRGB)
            if not window_minimized:
                draw_visibility_zone(image, hand_points)
            if not window_minimized:
                draw_text(
                    image,
                    f"Inverse: {'ON' if hand_inverse else 'OFF'}",
                    (10, 60),
                    (255, 255, 255),
                    0.5,
                )
                draw_text(
                    image,
                    f"Scroll speed: {scroll_speed}",
                    (10, 80),
                    (255, 255, 255),
                    0.5,
                )
                # Mouse status отображается ниже после обработки рук
                draw_text(
                    image,
                    f"Camera: {camera_frame_width}x{camera_frame_height} | Screen: {primary_monitor.width}x{primary_monitor.height}",
                    (10, 120),
                    (180, 220, 255),
                    0.45,
                )
            scroll_direction = None
            gesture_text = "Hand Control"
            gesture_color = (255, 255, 255)
            is_fist = False  # Инициализируем для отображения статуса
            hand_processed = False
            if hand_results.multi_hand_landmarks:
                for hand_index, handLms in enumerate(hand_results.multi_hand_landmarks):
                    handedness = None
                    if hand_results.multi_handedness and hand_index < len(
                        hand_results.multi_handedness
                    ):
                        handedness = hand_results.multi_handedness[hand_index]
                    if get_hand_detection_score(handedness) < HAND_MIN_DETECTION_SCORE:
                        continue
                    if not window_minimized:
                        draw_utils.draw_landmarks(
                            image, handLms, mp.solutions.hands.HAND_CONNECTIONS
                        )
                    current_time = time.time()
                    last_valid_hand_seen_at = current_time
                    hand_processed = True
                    dt = clamp(current_time - last_hand_frame_time, 0.001, 0.1)
                    last_hand_frame_time = current_time
                    gestures_allowed = True
                    click_ready = False
                    click_pressed = False
                    click_released = True
                    is_drag_gesture = False

                    # ===== ОБРАБОТКА DRAG (КУЛАК + СПЕЦЖЕСТ) =====
                    fist_detected = recognize_fist_gesture(handLms)
                    fist_confidence = update_confidence(
                        fist_confidence,
                        fist_detected,
                        dt,
                        rise_time=0.08,
                        fall_time=0.15,
                    )
                    is_fist = fist_confidence >= 0.8

                    raw_drag_gesture = recognize_drag_hold_gesture(handLms)
                    drag_gesture_confidence = update_confidence(
                        drag_gesture_confidence,
                        raw_drag_gesture,
                        dt,
                        rise_time=0.07,
                        fall_time=0.14,
                    )
                    drag_threshold = (
                        DRAG_GESTURE_CONFIDENCE_RELEASE
                        if is_drag_gesture or state.mouse_pressed
                        else DRAG_GESTURE_CONFIDENCE_ACTIVATE
                    )
                    is_drag_gesture = drag_gesture_confidence >= drag_threshold
                    drag_requested = is_fist or is_drag_gesture
                    handle_mouse_press(drag_requested)

                    # ===== ОБРАБОТКА КЛИКА (PINCH) =====
                    # Клик не обрабатываем если активен drag любого типа
                    if not drag_requested:
                        click_ready = recognize_click_ready_gesture(handLms)
                        raw_click_pressed = recognize_click_pressed_gesture(handLms)
                        click_released = recognize_click_released_gesture(handLms)
                        click_confidence = update_confidence(
                            click_confidence,
                            raw_click_pressed,
                            dt,
                            rise_time=0.07,
                            fall_time=0.14,
                        )
                        click_threshold = (
                            CLICK_CONFIDENCE_RELEASE
                            if pinch_was_pressed
                            else CLICK_CONFIDENCE_ACTIVATE
                        )
                        click_pressed = click_confidence >= click_threshold
                        # ===== ОБРАБОТКА СКРОЛЛА =====
                        # Скролл не работает если активен клик или drag
                        if gestures_allowed:
                            if not click_pressed and not click_ready and not drag_requested:
                                raw_scroll = recognize_scroll_gesture(handLms)
                                scroll_up_confidence = update_confidence(
                                    scroll_up_confidence,
                                    raw_scroll == "scroll_up",
                                    dt,
                                    rise_time=0.06,
                                    fall_time=0.12,
                                )
                                scroll_down_confidence = update_confidence(
                                    scroll_down_confidence,
                                    raw_scroll == "scroll_down",
                                    dt,
                                    rise_time=0.06,
                                    fall_time=0.12,
                                )
                                if (
                                    scroll_up_confidence >= 0.8
                                    and scroll_up_confidence >= scroll_down_confidence
                                ):
                                    scroll_direction = "scroll_up"
                                elif scroll_down_confidence >= 0.8:
                                    scroll_direction = "scroll_down"
                                else:
                                    scroll_direction = None
                            else:
                                scroll_up_confidence = update_confidence(
                                    scroll_up_confidence,
                                    False,
                                    dt,
                                    rise_time=0.06,
                                    fall_time=0.1,
                                )
                                scroll_down_confidence = update_confidence(
                                    scroll_down_confidence,
                                    False,
                                    dt,
                                    rise_time=0.06,
                                    fall_time=0.1,
                                )
                    else:
                        click_confidence = update_confidence(
                            click_confidence,
                            False,
                            dt,
                            rise_time=0.07,
                            fall_time=0.12,
                        )
                        scroll_up_confidence = update_confidence(
                            scroll_up_confidence,
                            False,
                            dt,
                            rise_time=0.06,
                            fall_time=0.1,
                        )
                        scroll_down_confidence = update_confidence(
                            scroll_down_confidence,
                            False,
                            dt,
                            rise_time=0.06,
                            fall_time=0.1,
                        )
                    movement_scale = 1.0
                    if click_ready or click_pressed:
                        movement_scale = CLICK_PRECISION_MOVE_SCALE
                    cursor_locked = False
                    move_cursor(
                        handLms,
                        primary_monitor.width,
                        primary_monitor.height,
                        cursor_locked=cursor_locked,
                        screen_left=primary_monitor.x,
                        screen_top=primary_monitor.y,
                        movement_scale=movement_scale,
                    )
                    if gestures_allowed and not drag_requested:
                        pinch_gesture_text, pinch_gesture_color = handle_pinch_drag_and_click(
                            raw_click_pressed, current_time
                        )
                        if pinch_gesture_text:
                            gesture_text = pinch_gesture_text
                            gesture_color = pinch_gesture_color
                    if gestures_allowed:
                        if click_state == "clicked":
                            if click_released:
                                click_state = "none"
                        elif click_ready and not drag_hold_active:
                            click_state = "ready"
                        elif not click_ready and not click_pressed and not drag_hold_active:
                            click_state = "none"
                        if scroll_direction:
                            if handle_scroll_gesture(scroll_direction):
                                gesture_text = f"SCROLL: {scroll_direction.split('_')[1].upper()}"
                                gesture_color = (255, 255, 0)
                        if is_fist:
                            gesture_text = "FIST - DRAG"
                            gesture_color = (255, 100, 0)
                        elif is_drag_gesture and state.mouse_pressed:
                            gesture_text = "HOLD DRAG"
                            gesture_color = (255, 140, 0)
                        elif drag_hold_active:
                            gesture_text = "PINCH DRAG"
                            gesture_color = (255, 100, 0)
                        elif click_ready:
                            gesture_text = "PINCH READY"
                            gesture_color = (255, 255, 0)
                        elif scroll_direction is None and not click_pressed:
                            gesture_text = "Point to move"
                            gesture_color = (255, 255, 255)
                        break
            if not hand_processed:
                if time.time() - last_valid_hand_seen_at >= HAND_GESTURE_RECOVERY_DELAY:
                    reset_hand_gesture_state(release_mouse=True)
                gesture_text = "No hand detected"
                gesture_color = (180, 180, 180)
            if not window_minimized:
                # Отображаем статус мыши с актуальным is_fist
                mouse_status = "RELEASED"
                mouse_color = (0, 255, 0)
                if state.mouse_pressed:
                    mouse_status = "DRAG (FIST)" if is_fist else "DRAG"
                    mouse_color = (255, 100, 0) if is_fist else (0, 0, 255)
                draw_text(image, f"Mouse: {mouse_status}", (10, 100), mouse_color, 0.5)
                draw_text(image, gesture_text, (10, 150), gesture_color, 0.7)
                image = hand_panel.draw(image, state.panel_visible)
        # =========================
        # EYE CONTROL BLOCK (HEATMAP / CURSOR)
        # =========================
        elif current_mode in ["heatmap", "cursor"]:
            face_results = face_mesh.process(imageRGB)
            if calibrator.calibrating:
                if calibrator.partial_calibration_mode:
                    mode_text = "PARTIAL CALIBRATION"
                    point_info = f"Point {calibrator.current_point + 1}: {calibrator.points[calibrator.current_point][2]}"
                else:
                    mode_text = "ADVANCED CALIBRATION"
                    if calibrator.current_point < len(calibrator.points):
                        point_info = f"Point {calibrator.current_point + 1}/{len(calibrator.points)}: {calibrator.points[calibrator.current_point][2]}"
                    else:
                        point_info = f"Point {calibrator.current_point + 1}/{len(calibrator.points)}: Processing..."
                draw_text(image, mode_text, (10, 60), (0, 255, 0), 0.9)
                calibrator.update()
                draw_text(image, point_info, (10, 90), (255, 255, 255), 0.7)
                if calibrator.manual_mode:
                    draw_text(
                        image,
                        "MANUAL MODE: Look at GREEN point, press SPACE",
                        (10, 120),
                        (0, 255, 0),
                        0.6,
                    )
                else:
                    draw_text(
                        image,
                        "AUTO MODE: Look at GREEN point for 2 seconds",
                        (10, 120),
                        (0, 255, 0),
                        0.6,
                    )
                if face_results and face_results.multi_face_landmarks:
                    for faceLms in face_results.multi_face_landmarks:
                        image = draw_eye_landmarks(image, faceLms)
                        image = draw_face_triangle(image, faceLms, head_tracker)
                        eye_data = get_eye_data_for_calibration(
                            faceLms, image.shape[1], image.shape[0]
                        )
                        if eye_data:
                            left_x, left_y, right_x, right_y = eye_data
                            pupil_center_x = int(
                                ((left_x + right_x) / 2) * image.shape[1]
                            )
                            pupil_center_y = int(
                                ((left_y + right_y) / 2) * image.shape[0]
                            )
                            cv2.drawMarker(
                                image,
                                (pupil_center_x, pupil_center_y),
                                (255, 200, 0),
                                cv2.MARKER_CROSS,
                                20,
                                2,
                            )
                            current_point = calibrator.get_current_point()
                            if current_point:
                                target_x, target_y, name = current_point
                                cv2.circle(
                                    image, (target_x, target_y), 25, (0, 255, 0), 3
                                )
                                cv2.circle(
                                    image, (target_x, target_y), 10, (0, 255, 0), -1
                                )
                                cv2.putText(
                                    image,
                                    "LOOK HERE",
                                    (target_x - 40, target_y - 30),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.6,
                                    (0, 255, 0),
                                    2,
                                )
                                if not calibrator.manual_mode and eye_data:
                                    if calibrator.update_auto_capture_pupil(
                                        eye_data, image.shape[1], image.shape[0]
                                    ):
                                        if calibrator._pending_avg_eye_data is not None:
                                            success, is_partial = (
                                                calibrator.record_calibration_point(
                                                    calibrator._pending_avg_eye_data
                                                )
                                            )
                                            calibrator._pending_avg_eye_data = None
                                            if success and is_partial:
                                                print(
                                                    f"вњ“ Point {calibrator.current_point} auto-captured (averaged)"
                                                )
                                            elif (
                                                success
                                                and not is_partial
                                                and not calibrator.calibrating
                                            ):
                                                print("вњ“ Full calibration complete!")
                                if calibrator.stable_gaze_start_time > 0:
                                    elapsed = (
                                        time.time() - calibrator.stable_gaze_start_time
                                    )
                                    progress = min(
                                        1.0, elapsed / calibrator.capture_delay
                                    )
                                    radius = 35
                                    angle_end = int(360 * progress)
                                    cv2.ellipse(
                                        image,
                                        (target_x, target_y),
                                        (radius, radius),
                                        0,
                                        0,
                                        angle_end,
                                        (0, 255, 255),
                                        3,
                                    )
                                    cv2.putText(
                                        image,
                                        f"FIXING: {int(progress * 100)}%",
                                        (target_x - 50, target_y - 50),
                                        cv2.FONT_HERSHEY_SIMPLEX,
                                        0.5,
                                        (0, 255, 255),
                                        2,
                                    )
                                else:
                                    cv2.putText(
                                        image,
                                        "Look at GREEN point",
                                        (target_x - 60, target_y - 50),
                                        cv2.FONT_HERSHEY_SIMPLEX,
                                        0.5,
                                        (200, 200, 200),
                                        1,
                                    )
                        head_tracker.calibrate_neutral_pose(
                            faceLms, image.shape[1], image.shape[0]
                        )
                image = calibrator.draw_calibration_points(image, draw_all=True)
                image = calibrator.draw_auto_capture_status(image)
                if not face_results or not face_results.multi_face_landmarks:
                    draw_text(
                        image,
                        "FACE NOT DETECTED",
                        (image.shape[1] // 2 - 150, image.shape[0] // 2),
                        (0, 0, 255),
                        0.7,
                    )
                if (
                    calibrator.partial_calibration_mode
                    and hasattr(calibrator, "area_calibration_mode")
                    and calibrator.area_calibration_mode
                ):
                    total = len(calibrator.area_calibration_indices)
                    current = calibrator.area_calibration_current_index + 1
                    draw_text(
                        image,
                        f"Area calibration: {current}/{total} points",
                        (10, 150),
                        (0, 255, 255),
                        0.6,
                    )
            elif partial_calibration_select_mode:
                draw_text(
                    image,
                    "PARTIAL CALIBRATION - SELECT POINT",
                    (10, 60),
                    (0, 200, 255),
                    0.9,
                )
                draw_text(
                    image,
                    "Click on point or press 1-9, L/R/U/D/C for area, ESC to cancel",
                    (10, 90),
                    (255, 255, 255),
                    0.7,
                )
                h, w = image.shape[:2]
                for i, point in enumerate(calibrator.points):
                    if len(point) == 4:
                        x_norm, y_norm, name, _ = point
                    else:
                        x_norm, y_norm, name = point[:3]
                    x = int(x_norm * w)
                    y = int(y_norm * h)
                    cv2.circle(image, (x, y), 25, (0, 150, 255), -1)
                    cv2.circle(image, (x, y), 30, (0, 100, 200), 3)
                    cv2.putText(
                        image,
                        str(i + 1),
                        (x - 8, y + 8),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 0),
                        3,
                    )
                    cv2.putText(
                        image,
                        str(i + 1),
                        (x - 8, y + 8),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (255, 255, 255),
                        2,
                    )
                    text_size = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[
                        0
                    ]
                    cv2.putText(
                        image,
                        name,
                        (x - text_size[0] // 2, y - 35),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4,
                        (255, 255, 255),
                        1,
                    )
                key = cv2.waitKey(1) & 0xFF
                if key == ord("l") or key == ord("L"):
                    if calibrator.start_area_calibration("left"):
                        partial_calibration_select_mode = False
                        print(
                            "Left area calibration started. Look at the GREEN points."
                        )
                elif key == ord("r") or key == ord("R"):
                    if calibrator.start_area_calibration("right"):
                        partial_calibration_select_mode = False
                elif key == ord("u") or key == ord("U"):
                    if calibrator.start_area_calibration("top"):
                        partial_calibration_select_mode = False
                elif key == ord("d") or key == ord("D"):
                    if calibrator.start_area_calibration("bottom"):
                        partial_calibration_select_mode = False
                elif key == ord("c") or key == ord("C"):
                    if calibrator.start_area_calibration("center"):
                        partial_calibration_select_mode = False
                elif key == 27:
                    partial_calibration_select_mode = False
                    print("Partial calibration cancelled.")
            else:
                y_offset = 60
                if current_mode == "heatmap":
                    status_color = (0, 255, 0) if heatmap_active else (0, 0, 255)
                    status_text = (
                        f"Heatmap: {'RECORDING' if heatmap_active else 'INACTIVE'}"
                    )
                    draw_text(image, status_text, (10, y_offset), status_color, 0.7)
                    y_offset += 30
                else:
                    draw_text(
                        image, "Mouse Control: ACTIVE", (10, y_offset), (0, 255, 0), 0.7
                    )
                    y_offset += 30
                if calibrator.calibration_complete:
                    calib_status = "CALIBRATED"
                    calib_color = (0, 255, 0)
                else:
                    calib_status = "NOT CALIBRATED"
                    calib_color = (255, 0, 0)
                draw_text(
                    image,
                    f"Calibration: {calib_status}",
                    (10, y_offset),
                    calib_color,
                    0.6,
                )
                y_offset += 30
                if head_tracker.head_calibrated:
                    head_status = "Head: CALIBRATED"
                    head_color = (0, 255, 0)
                else:
                    head_status = "Head: NOT CALIBRATED (press B)"
                    head_color = (255, 100, 0)
                draw_text(image, head_status, (10, y_offset), head_color, 0.6)
                y_offset += 25
                if HYBRID_MODE_ENABLED:
                    hybrid_status = "Hybrid: ON (press Y to toggle)"
                    hybrid_color = (0, 255, 255)
                else:
                    hybrid_status = "Hybrid: OFF (press Y to toggle)"
                    hybrid_color = (100, 100, 100)
                draw_text(image, hybrid_status, (10, y_offset), hybrid_color, 0.5)
                y_offset += 25
                if head_tracker.head_calibrated:
                    yaw_val = head_tracker.last_yaw
                    pitch_val = head_tracker.last_pitch
                    roll_val = head_tracker.last_roll
                    draw_text(
                        image,
                        f"Yaw: {yaw_val:.2f}",
                        (10, y_offset),
                        (255, 200, 100),
                        0.5,
                    )
                    y_offset += 18
                    draw_text(
                        image,
                        f"Pitch: {pitch_val:.2f}",
                        (10, y_offset),
                        (255, 200, 100),
                        0.5,
                    )
                    y_offset += 18
                    draw_text(
                        image,
                        f"Roll: {roll_val:.2f}",
                        (10, y_offset),
                        (255, 200, 100),
                        0.5,
                    )
                    y_offset += 25
                    draw_text(
                        image,
                        f"Compensation: {head_tracker.yaw_compensation_strength:.2f}",
                        (10, y_offset),
                        (200, 200, 100),
                        0.5,
                    )
                    y_offset += 18
                    draw_text(
                        image, "Use [/] to adjust", (10, y_offset), (150, 150, 150), 0.4
                    )
                    y_offset += 25
                else:
                    draw_text(
                        image,
                        "Press B to calibrate head",
                        (10, y_offset),
                        (255, 200, 0),
                        0.5,
                    )
                    y_offset += 25
                if HYBRID_MODE_ENABLED and hybrid_tracker:
                    image = hybrid_tracker.draw_debug_info(image)
                if face_results and face_results.multi_face_landmarks:
                    for faceLms in face_results.multi_face_landmarks:
                        image = draw_eye_landmarks(image, faceLms)
                        if head_tracker.head_calibrated:
                            yaw, pitch, roll = (
                                head_tracker.last_yaw,
                                head_tracker.last_pitch,
                                head_tracker.last_roll,
                            )
                            if head_calibration_state.active:
                                head_calibration_state.update(
                                    yaw, pitch, head_tracker, hybrid_tracker
                                )
                        if HYBRID_MODE_ENABLED and hybrid_tracker:
                            gaze_x, gaze_y = calculate_gaze_position(
                                faceLms,
                                image.shape[1],
                                image.shape[0],
                                calibrator,
                                head_tracker,
                                hybrid_tracker,
                            )
                        else:
                            gaze_x, gaze_y = calculate_gaze_position(
                                faceLms,
                                image.shape[1],
                                image.shape[0],
                                calibrator,
                                head_tracker,
                            )
                        if gaze_x is not None and gaze_y is not None:
                            if current_mode == "heatmap":
                                cv2.circle(
                                    image, (gaze_x, gaze_y), 12, (0, 255, 255), -1
                                )
                                cv2.circle(
                                    image, (gaze_x, gaze_y), 14, (0, 200, 200), 2
                                )
                                cv2.line(
                                    image,
                                    (gaze_x - 8, gaze_y),
                                    (gaze_x + 8, gaze_y),
                                    (0, 0, 0),
                                    2,
                                )
                                cv2.line(
                                    image,
                                    (gaze_x, gaze_y - 8),
                                    (gaze_x, gaze_y + 8),
                                    (0, 0, 0),
                                    2,
                                )
                                if floating_gaze_enabled and floating_gaze_indicator:
                                    monitor = get_monitors()[0]
                                    screen_x = int(
                                        gaze_x / image.shape[1] * monitor.width
                                    )
                                    screen_y = int(
                                        gaze_y / image.shape[0] * monitor.height
                                    )
                                    floating_gaze_indicator.update_position(
                                        screen_x, screen_y
                                    )
                                if heatmap_active:
                                    segment_idx = get_grid_segment(
                                        gaze_x, gaze_y, image.shape[1], image.shape[0]
                                    )
                                    update_heatmap(segment_idx, time.time())
                            else:
                                cv2.circle(image, (gaze_x, gaze_y), 8, (0, 255, 0), 2)
                                cv2.line(
                                    image,
                                    (gaze_x - 10, gaze_y),
                                    (gaze_x + 10, gaze_y),
                                    (0, 255, 0),
                                    2,
                                )
                                cv2.line(
                                    image,
                                    (gaze_x, gaze_y - 10),
                                    (gaze_x, gaze_y + 10),
                                    (0, 255, 0),
                                    2,
                                )
                                control_mouse_cursor(
                                    gaze_x, gaze_y, image.shape[1], image.shape[0]
                                )
                                draw_text(
                                    image,
                                    f"Cursor: ({gaze_x}, {gaze_y})",
                                    (10, y_offset + 20),
                                    (0, 255, 100),
                                    0.5,
                                )
                if current_mode == "heatmap":
                    image = draw_heatmap_grid(image, image.shape[1], image.shape[0])
                if head_calibration_state.active:
                    image = head_calibration_state.draw(image)
                if current_mode == "heatmap":
                    image = heatmap_panel.draw(image, state.panel_visible)
                else:
                    image = cursor_panel.draw(image, state.panel_visible)
        if not window_minimized:
            cv2.imshow(WINDOW_NAME, image)
        if is_control_window_closed():
            print("Window closed. Exiting program...")
            break
        key = cv2.waitKey(1) & 0xFF
        if window_minimized:
            time.sleep(0.001)
        if current_mode in ["heatmap", "cursor"] and calibrator.calibrating:
            if key == ord("m") or key == ord("M"):
                calibrator.toggle_capture_mode()
                space_key_pressed = False
            elif key == ord(" "):
                if not space_key_pressed:
                    space_key_pressed = True
                    print(f"Manual capture for point {calibrator.current_point + 1}...")
                    if face_results and face_results.multi_face_landmarks:
                        for faceLms in face_results.multi_face_landmarks:
                            eye_data = get_eye_data_for_calibration(
                                faceLms, image.shape[1], image.shape[0]
                            )
                            if eye_data:
                                success, is_partial = (
                                    calibrator.record_calibration_point(eye_data)
                                )
                                if success and is_partial:
                                    print(
                                        f"вњ“ Point {calibrator.current_point} manually captured!"
                                    )
                                elif (
                                    success
                                    and not is_partial
                                    and not calibrator.calibrating
                                ):
                                    print("вњ“ Full calibration complete!")
                            head_tracker.calibrate_neutral_pose(
                                faceLms, image.shape[1], image.shape[0]
                            )
            elif key != ord(" "):
                space_key_pressed = False
            if key == 27:
                print("Calibration cancelled.")
                calibrator.calibrating = False
                calibrator.partial_calibration_mode = False
                space_key_pressed = False
        elif current_mode in ["heatmap", "cursor"] and partial_calibration_select_mode:
            if ord("1") <= key <= ord("9"):
                point_idx = key - ord("1")
                if calibrator.start_partial_calibration(point_idx):
                    partial_calibration_select_mode = False
                    print(f"Selected point {point_idx + 1} for recalibration")
            elif key == 27:
                print("Partial calibration cancelled.")
                partial_calibration_select_mode = False
        else:
            if key == ord("m") or key == ord("M"):
                handle_control_button_press("MODE")
                space_key_pressed = False
            elif key == ord(" ") and current_mode == "heatmap":
                if not space_key_pressed:
                    space_key_pressed = True
                    handle_control_button_press("START")
            elif key == ord("i") or key == ord("I"):
                if current_mode == "hand":
                    handle_control_button_press("INV")
            elif key == ord("c") or key == ord("C"):
                if current_mode in ["heatmap", "cursor"]:
                    handle_control_button_press("CALIB")
                space_key_pressed = False
            elif key == ord("p") or key == ord("P"):
                if current_mode in ["heatmap", "cursor"]:
                    handle_control_button_press("PARTIAL")
                space_key_pressed = False
            elif key == ord("f") or key == ord("F"):
                handle_control_button_press("FULL")
            elif (key == ord("+") or key == ord("=")) and current_mode == "heatmap":
                handle_control_button_press("GRID+")
            elif (key == ord("-") or key == ord("_")) and current_mode == "heatmap":
                handle_control_button_press("GRID-")
            elif key == ord("s") or key == ord("S") and current_mode == "heatmap":
                handle_control_button_press("SAVE")
            elif key == ord("h") or key == ord("H"):
                handle_control_button_press("H")
            elif key == ord("["):
                if current_mode in ["heatmap", "cursor"]:
                    new_strength = max(0, head_tracker.yaw_compensation_strength - 0.01)
                    head_tracker.set_compensation_strength(
                        yaw_strength=new_strength, pitch_strength=new_strength
                    )
                    print(f"Head compensation decreased to: {new_strength:.2f}")
            elif key == ord("]"):
                if current_mode in ["heatmap", "cursor"]:
                    new_strength = min(
                        0.5, head_tracker.yaw_compensation_strength + 0.01
                    )
                    head_tracker.set_compensation_strength(
                        yaw_strength=new_strength, pitch_strength=new_strength
                    )
                    print(f"Head compensation increased to: {new_strength:.2f}")
            elif key == ord("b") or key == ord("B"):
                if current_mode in ["heatmap", "cursor"]:
                    if face_results and face_results.multi_face_landmarks:
                        for faceLms in face_results.multi_face_landmarks:
                            head_tracker.calibrate_neutral_pose(
                                faceLms, image.shape[1], image.shape[0]
                            )
                            print("Head calibration completed!")
                    else:
                        print("No face detected for head calibration")
            elif key == ord("g") or key == ord("G"):
                if current_mode == "heatmap":
                    handle_control_button_press("GAZE_INDICATOR")
            elif key == ord("h") or key == ord("H"):
                if current_mode == "heatmap" and floating_gaze_enabled:
                    handle_control_button_press("HEATMAP_FLOAT")
            elif key == ord("r") or key == ord("R"):
                if current_mode in ["heatmap", "cursor"]:
                    calibrator.reset_calibration()
                    head_tracker.reset_calibration()
                    print("All calibrations reset")
            elif key == ord("y") or key == ord("Y"):
                toggle_hybrid_mode()
            elif key == ord("t") or key == ord("T"):
                if current_mode in ["heatmap", "cursor"]:
                    head_calibration_state.start()
                    print(
                        "Head calibration started. Follow the instructions on screen."
                    )
            elif key == ord("0"):
                if current_mode in ["heatmap", "cursor"]:
                    head_tracker.set_compensation_strength(
                        yaw_strength=0.15, pitch_strength=0.15, roll_strength=0.05
                    )
                    print("Head compensation reset to default")
            elif key == 27:
                handle_control_button_press("ESC")
            if key != ord(" "):
                space_key_pressed = False
    except Exception as e:
        print(f"Error in main loop: {e}")
        import traceback

        traceback.print_exc()
        continue
print("Saving calibration before exit...")
if state.mouse_pressed:
    if left_button_up():
        state.mouse_pressed = False
if calibrator.calibration_complete:
    calibrator.save_calibration()
if floating_gaze_indicator:
    floating_gaze_indicator.stop()
cap.release()
cv2.destroyAllWindows()
