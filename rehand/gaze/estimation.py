from __future__ import annotations

import time

import cv2
import numpy as np
import pyautogui
from screeninfo import get_monitors

from .constants import *
from .tracker import dead_zone_filter, gaze_smoother

NOSE_TIP = 1
LEFT_EYEBROW_INNER = 105
RIGHT_EYEBROW_INNER = 334
CHIN = 152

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
