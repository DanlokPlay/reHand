from __future__ import annotations

import json
import math
import os
import time
from datetime import datetime

import cv2
import numpy as np

from .constants import *
from .storage import save_json_data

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
