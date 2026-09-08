from __future__ import annotations

import queue
import threading
import time
import tkinter as tk
from datetime import datetime

import cv2

from .constants import HEATMAP_COLORS
from .storage import save_json_data

GRID_COLS = 5
GRID_ROWS = 6
GRID_UPDATE_INTERVAL = 0.1
heatmap_active = False
heatmap_start_time = 0.0
heatmap_data = {}
current_grid_segment = None
last_grid_update_time = 0.0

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

def initialize_heatmap():
    global heatmap_data
    fresh_data = {
        "grid_cols": GRID_COLS,
        "grid_rows": GRID_ROWS,
        "total_segments": GRID_COLS * GRID_ROWS,
        "segment_times": [0.0] * (GRID_COLS * GRID_ROWS),
        "start_time": 0,
        "total_time": 0,
        "current_segment": None,
        "segment_entries": [0] * (GRID_COLS * GRID_ROWS),
    }
    heatmap_data.clear()
    heatmap_data.update(fresh_data)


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


initialize_heatmap()
