from __future__ import annotations

import math
import time
from collections import deque

import cv2
import numpy as np

from .constants import *

NOSE_TIP = 1
NOSE_BRIDGE = 168
LEFT_EYEBROW_INNER = 105
LEFT_EYEBROW_OUTER = 70
RIGHT_EYEBROW_INNER = 334
RIGHT_EYEBROW_OUTER = 300
CHIN = 152
FOREHEAD_CENTER = 10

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


dead_zone_filter = DeadZoneFilter(
    radius=DEAD_ZONE_RADIUS,
    smooth_factor=DEAD_ZONE_SMOOTH_FACTOR,
    hysteresis=DEAD_ZONE_HYSTERESIS,
)
gaze_smoother = GazeSmoother(window_size=GAZE_HISTORY_SIZE, smooth_factor=0.7)

