from __future__ import annotations

import threading
import time
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np
from screeninfo import get_monitors

from .camera import AsyncCameraLoader, CameraService
from .config import HAND_TUNING, TARGET_HEIGHT, TARGET_WIDTH, WINDOW_NAME
from .gaze import core as gaze_core
from .gaze import heatmap as gaze_heatmap
from .gaze import tracker as gaze_tracker
from .gaze.core import *  # Existing gaze/heatmap behavior is preserved during extraction.
from .hand.controller import CommandType, HandController
from .hand.cursor import PalmPoseEstimator, RelativeCursorMapper, ScreenRect
from .hand.gestures import GestureHistory, observe_gestures
from .hand.tracker import (
    EdgeStabilityGate,
    StableHandSelector,
    face_exclusion_boxes,
)
from .mouse import MouseController
from .performance import FrameRateMeter
from .state import AppMode, CameraStatus, DashboardState, StartupStage
from .ui import DashboardRenderer, LoadingRenderer
from .ui.legacy_panels import CursorControlPanel, HeatmapControlPanel
from .window import WindowController


HAND_POINTS_DEFAULT = [(0.25, 0.25), (0.75, 0.25), (0.75, 0.75), (0.25, 0.75)]

window: WindowController
loading_renderer: LoadingRenderer
dashboard_renderer: DashboardRenderer
mouse_controller: MouseController
camera_service: Optional[CameraService] = None
hands = None
draw_utils = None
face_mesh = None
pose = None
mp_pose = None
current_mode = "hand"
program_running = True
hand_inverse = True
hand_points = list(HAND_POINTS_DEFAULT)
selected_point = None
zone_edit_mode = False
scroll_speed = HAND_TUNING.scroll_speed
startup_action: Optional[str] = None
floating_gaze_indicator = None
floating_gaze_enabled = False
floating_heatmap_enabled = False


class RuntimeState:
    def __init__(self) -> None:
        self.panel_visible = True
        self.fullscreen_window = False

    def toggle_panel(self) -> None:
        self.panel_visible = not self.panel_visible

    def toggle_fullscreen_window(self, _title: str = WINDOW_NAME) -> None:
        self.fullscreen_window = window.toggle_fullscreen()


state = RuntimeState()
dashboard_state = DashboardState()
hand_controller = HandController()
hand_selector: StableHandSelector
cursor_mapper: RelativeCursorMapper
palm_pose_estimator = PalmPoseEstimator()
heatmap_panel = HeatmapControlPanel()
cursor_panel = CursorControlPanel()
primary_monitor = None
calibrator = None
head_tracker = None
hybrid_tracker = None
head_calibration_state = None
partial_calibration_select_mode = False
space_key_pressed = False


def initialize_mediapipe():
    hand_model = mp.solutions.hands.Hands(
        # Cursor control intentionally follows one hand. Asking MediaPipe for a
        # second hand costs about 5 ms per frame on the target machine.
        max_num_hands=1,
        # The lite landmark model leaves CPU time for temporal stabilization
        # and the dashboard; the latter removes the jitter it would otherwise expose.
        model_complexity=0,
        min_detection_confidence=0.58,
        min_tracking_confidence=0.50,
    )
    face_model = mp.solutions.face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.3,
    )
    pose_api = mp.solutions.pose
    pose_model = pose_api.Pose(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return hand_model, mp.solutions.drawing_utils, face_model, pose_model, pose_api


def resize_image(image, target_width: int, target_height: int):
    height, width = image.shape[:2]
    scale = min(target_width / width, target_height / height)
    resized_width = max(1, int(round(width * scale)))
    resized_height = max(1, int(round(height * scale)))
    resized = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
    result = np.zeros((target_height, target_width, 3), dtype=np.uint8)
    left = (target_width - resized_width) // 2
    top = (target_height - resized_height) // 2
    result[top : top + resized_height, left : left + resized_width] = resized
    return result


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


def _loading_mouse(event, x, y, _flags, _param) -> None:
    global startup_action
    if event == cv2.EVENT_LBUTTONDOWN:
        startup_action = loading_renderer.hit_test(x, y)


def _dashboard_mouse(event, x, y, flags, param) -> None:
    global startup_action
    if event == cv2.EVENT_LBUTTONDOWN:
        startup_action = dashboard_renderer.hit_test(x, y)
    on_mouse(event, x, y, flags, param)


def _execute_commands(commands) -> None:
    for command in commands:
        if command.type == CommandType.LEFT_DOWN:
            mouse_controller.left_down()
        elif command.type == CommandType.LEFT_UP:
            mouse_controller.left_up()
        elif command.type == CommandType.CLICK:
            mouse_controller.click()
        elif command.type == CommandType.DOUBLE_CLICK:
            mouse_controller.double_click()
        elif command.type == CommandType.SCROLL:
            mouse_controller.scroll(command.amount)


def _start_model_loader():
    result = {"models": None, "error": None}
    done = threading.Event()

    def load() -> None:
        try:
            result["models"] = initialize_mediapipe()
        except Exception as error:  # pragma: no cover - hardware/runtime dependent
            result["error"] = str(error)
        finally:
            done.set()

    threading.Thread(target=load, name="mediapipe-loader", daemon=True).start()
    return result, done


def _wait_for_startup(existing_models=None):
    global camera_service, startup_action
    if existing_models is None:
        model_result, models_done = _start_model_loader()
    else:
        model_result = {"models": existing_models, "error": None}
        models_done = threading.Event()
        models_done.set()
    camera_service = CameraService()
    camera_loader = AsyncCameraLoader(camera_service)
    camera_loader.start()
    cv2.setMouseCallback(WINDOW_NAME, _loading_mouse)

    while True:
        camera_status = camera_loader.snapshot()
        if model_result["error"]:
            camera_status = CameraStatus(
                stage=StartupStage.ERROR,
                error=f"Не удалось загрузить распознавание: {model_result['error']}",
            )
        frame = loading_renderer.draw(camera_status, models_done.is_set())
        window.show(frame)
        key = cv2.waitKey(16) & 0xFF
        if key == 27 or window.is_closed() or startup_action == "EXIT":
            return None
        if camera_loader.done.is_set() and camera_status.error:
            if startup_action == "RETRY":
                startup_action = None
                camera_service.close()
                camera_service = CameraService()
                camera_loader = AsyncCameraLoader(camera_service)
                camera_loader.start()
            continue
        if model_result["error"]:
            if startup_action == "RETRY":
                startup_action = None
                model_result, models_done = _start_model_loader()
            continue
        if camera_status.ready and models_done.is_set():
            return model_result["models"]


def set_mode(mode: str) -> None:
    global current_mode, heatmap_active
    if mode not in ("hand", "cursor", "heatmap") or mode == current_mode:
        return
    if current_mode == "hand":
        mouse_controller.release_all()
    mapper = globals().get("cursor_mapper")
    if mapper is not None:
        mapper.reset(mouse_controller.position())
    estimator = globals().get("palm_pose_estimator")
    if estimator is not None:
        estimator.reset()
    current_mode = mode
    dashboard_state.mode = AppMode(mode)
    mouse_x_history.clear()
    mouse_y_history.clear()
    if gaze_smoother:
        gaze_smoother.reset()
    if current_mode != "heatmap" and heatmap_active:
        heatmap_active = False


def handle_control_button_press(button_name: str) -> None:
    global current_mode, hand_inverse, scroll_speed, heatmap_active, heatmap_start_time
    global partial_calibration_select_mode, floating_gaze_indicator
    global floating_gaze_enabled, floating_heatmap_enabled, program_running
    if button_name == "MODE":
        next_mode = {"hand": "heatmap", "heatmap": "cursor", "cursor": "hand"}[current_mode]
        set_mode(next_mode)
    elif button_name == "CALIB_HEAD":
        head_tracker.reset_calibration()
        print("Head calibration reset. Press B while looking straight ahead.")
    elif button_name == "INV" and current_mode == "hand":
        hand_inverse = not hand_inverse
        cursor_mapper.inverse_x = hand_inverse
    elif button_name == "SPEED+" and current_mode == "hand":
        scroll_speed = min(HAND_TUNING.scroll_speed_maximum, scroll_speed + 1)
        hand_controller.scroll_speed = scroll_speed
    elif button_name == "SPEED-" and current_mode == "hand":
        scroll_speed = max(HAND_TUNING.scroll_speed_minimum, scroll_speed - 1)
        hand_controller.scroll_speed = scroll_speed
    elif button_name == "START" and current_mode == "heatmap":
        heatmap_active = not heatmap_active
        if heatmap_active:
            heatmap_start_time = time.time()
            gaze_heatmap.heatmap_data["start_time"] = heatmap_start_time
        else:
            gaze_heatmap.heatmap_data["total_time"] = time.time() - gaze_heatmap.heatmap_data["start_time"]
    elif button_name == "CALIB" and current_mode in ("heatmap", "cursor"):
        calibrator.start_calibration()
        partial_calibration_select_mode = False
        gaze_smoother.reset()
    elif button_name == "PARTIAL" and current_mode in ("heatmap", "cursor"):
        partial_calibration_select_mode = True
    elif button_name == "GAZE_INDICATOR" and current_mode == "heatmap":
        if floating_gaze_indicator is None:
            floating_gaze_indicator = FloatingGazeIndicator(primary_monitor.width, primary_monitor.height)
            floating_gaze_indicator.start()
            floating_gaze_indicator.show()
            floating_gaze_enabled = True
        elif floating_gaze_enabled:
            floating_gaze_indicator.hide()
            floating_gaze_enabled = False
        else:
            floating_gaze_indicator.show()
            floating_gaze_enabled = True
    elif button_name == "HEATMAP_FLOAT" and current_mode == "heatmap":
        if floating_gaze_indicator is not None and not floating_heatmap_enabled:
            floating_gaze_indicator.start_heatmap(gaze_heatmap.GRID_COLS, gaze_heatmap.GRID_ROWS)
            floating_heatmap_enabled = True
        elif floating_gaze_indicator is not None:
            floating_gaze_indicator.stop_heatmap()
            floating_heatmap_enabled = False
    elif button_name == "GRID+" and current_mode == "heatmap":
        gaze_heatmap.GRID_COLS = min(10, gaze_heatmap.GRID_COLS + 1)
        gaze_heatmap.GRID_ROWS = min(10, gaze_heatmap.GRID_ROWS + 1)
        gaze_heatmap.initialize_heatmap()
    elif button_name == "GRID-" and current_mode == "heatmap":
        gaze_heatmap.GRID_COLS = max(2, gaze_heatmap.GRID_COLS - 1)
        gaze_heatmap.GRID_ROWS = max(2, gaze_heatmap.GRID_ROWS - 1)
        gaze_heatmap.initialize_heatmap()
    elif button_name == "FULL":
        state.toggle_fullscreen_window()
    elif button_name == "SAVE" and current_mode == "heatmap":
        gaze_core.save_heatmap_data()
    elif button_name == "H":
        state.toggle_panel()
    elif button_name == "ESC":
        mouse_controller.release_all()
        program_running = False


def on_mouse(event, x, y, _flags, param) -> None:
    global selected_point, zone_edit_mode, hand_inverse, partial_calibration_select_mode
    image = param[0] if param else None
    if current_mode == "hand":
        if event == cv2.EVENT_LBUTTONDOWN:
            action = dashboard_renderer.hit_test(x, y)
            if action == "HAND_MODE":
                set_mode("hand")
            elif action == "CURSOR_MODE":
                set_mode("cursor")
            elif action == "HEATMAP_MODE":
                set_mode("heatmap")
            elif action == "TOGGLE_INVERSE":
                handle_control_button_press("INV")
            elif action == "TOGGLE_LANDMARKS":
                dashboard_state.show_landmarks = not dashboard_state.show_landmarks
            elif action == "SPEED_UP":
                handle_control_button_press("SPEED+")
            elif action == "SPEED_DOWN":
                handle_control_button_press("SPEED-")
            elif action == "EDIT_ZONE":
                zone_edit_mode = not zone_edit_mode
            elif zone_edit_mode:
                stage_right = TARGET_WIDTH - dashboard_renderer.SIDEBAR_WIDTH
                stage_top = dashboard_renderer.HEADER_HEIGHT
                if 0 <= x <= stage_right and stage_top <= y <= TARGET_HEIGHT:
                    normalized_x, normalized_y = dashboard_renderer.screen_to_normalized(x, y)
                    selected_point = min(
                        range(len(hand_points)),
                        key=lambda index: (hand_points[index][0] - normalized_x) ** 2
                        + (hand_points[index][1] - normalized_y) ** 2,
                    )
        elif event == cv2.EVENT_MOUSEMOVE and selected_point is not None and zone_edit_mode:
            normalized_x, normalized_y = dashboard_renderer.screen_to_normalized(x, y)
            hand_points[selected_point] = (
                max(0.02, min(0.98, normalized_x)),
                max(0.02, min(0.98, normalized_y)),
            )
            hand_selector.work_zone = tuple(hand_points)
        elif event == cv2.EVENT_LBUTTONUP:
            selected_point = None
        return

    if event != cv2.EVENT_LBUTTONDOWN:
        return
    panel = heatmap_panel if current_mode == "heatmap" else cursor_panel
    button_name, _ = panel.get_button_at_position(x, y, state.panel_visible)
    if button_name:
        handle_control_button_press(button_name)
        return
    if partial_calibration_select_mode and image is not None:
        point_index = calibrator.is_point_clicked(x, y, image.shape[1], image.shape[0])
        if point_index != -1 and calibrator.start_partial_calibration(point_index):
            partial_calibration_select_mode = False


def run() -> int:
    global window, loading_renderer, dashboard_renderer, mouse_controller
    global hands, draw_utils, face_mesh, pose, mp_pose, primary_monitor
    global hand_selector, cursor_mapper, calibrator, head_tracker, hybrid_tracker
    global head_calibration_state, program_running, camera_service, current_mode
    global partial_calibration_select_mode, space_key_pressed, startup_action
    global heatmap_active, heatmap_start_time
    global hand_controller, palm_pose_estimator, dashboard_state, state

    program_running = True
    current_mode = "hand"
    state = RuntimeState()
    dashboard_state = DashboardState()
    hand_controller = HandController()
    palm_pose_estimator = PalmPoseEstimator()
    mouse_controller = MouseController()
    window = WindowController(WINDOW_NAME, TARGET_WIDTH, TARGET_HEIGHT)
    window.create()
    loading_renderer = LoadingRenderer(TARGET_WIDTH, TARGET_HEIGHT)
    dashboard_renderer = DashboardRenderer(TARGET_WIDTH, TARGET_HEIGHT)
    models = _wait_for_startup()
    if models is None:
        camera_service.close()
        window.close()
        return 1
    hands, draw_utils, face_mesh, pose, mp_pose = models

    primary_monitor = get_monitors()[0]
    hand_selector = StableHandSelector(hand_points)
    cursor_mapper = RelativeCursorMapper(
        ScreenRect(primary_monitor.x, primary_monitor.y, primary_monitor.width, primary_monitor.height),
        inverse_x=hand_inverse,
    )
    current_x, current_y = mouse_controller.position()
    cursor_mapper.reset((current_x, current_y))
    calibrator = AdvancedEyeCalibrator(TARGET_WIDTH, TARGET_HEIGHT)
    head_tracker = HeadPoseTracker(smooth_factor=0.5)
    hybrid_tracker = HybridGazeTracker(TARGET_WIDTH, TARGET_HEIGHT)
    head_calibration_state = HeadCalibrationState()
    partial_calibration_select_mode = False
    space_key_pressed = False
    gaze_smoother.reset()
    heatmap_active = False
    heatmap_start_time = 0.0
    gaze_heatmap.initialize_heatmap()

    cv2.setMouseCallback(WINDOW_NAME, on_mouse, param=[None])
    fps_meter = FrameRateMeter()
    fps_meter.reset(time.monotonic())
    processing_fps = 0.0
    measured_mode = current_mode
    cached_face_boxes = []
    last_face_filter_at = 0.0
    last_safe_hand_at = time.monotonic()
    last_safe_gesture_at = last_safe_hand_at
    edge_gate = EdgeStabilityGate()
    gesture_edge_gate = EdgeStabilityGate()
    gesture_history = GestureHistory()
    camera_failures = 0
    face_results = None

    try:
        while program_running:
            if window.is_closed():
                break
            window_minimized = window.is_minimized()
            success, raw_image = camera_service.read()
            if not success or raw_image is None:
                camera_failures += 1
                if camera_failures < 4:
                    continue
                mouse_controller.release_all()
                hand_controller.state.enabled = False
                camera_service.close()
                startup_action = None
                existing_models = (hands, draw_utils, face_mesh, pose, mp_pose)
                models = _wait_for_startup(existing_models)
                if models is None:
                    break
                hands, draw_utils, face_mesh, pose, mp_pose = models
                camera_failures = 0
                fps_meter.reset(time.monotonic())
                cursor_mapper.reset(mouse_controller.position())
                palm_pose_estimator.reset()
                gesture_history.reset()
                edge_gate.reset()
                gesture_edge_gate.reset()
                last_safe_hand_at = time.monotonic()
                last_safe_gesture_at = last_safe_hand_at
                continue
            camera_failures = 0
            frame_started_at = time.monotonic()
            if current_mode != measured_mode:
                measured_mode = current_mode
                fps_meter.reset(frame_started_at)
            processing_fps = fps_meter.tick(frame_started_at)
            camera_height, camera_width = raw_image.shape[:2]

            if current_mode == "hand":
                cv2.setMouseCallback(WINDOW_NAME, on_mouse, param=[raw_image])
                hand_rgb = cv2.cvtColor(raw_image, cv2.COLOR_BGR2RGB)
                hand_results = hands.process(hand_rgb)
                now = time.monotonic()
                if (
                    hand_results.multi_hand_landmarks
                    and now - last_face_filter_at >= HAND_TUNING.face_filter_interval
                ):
                    hand_face_results = face_mesh.process(hand_rgb)
                    cached_face_boxes = face_exclusion_boxes(hand_face_results)
                    last_face_filter_at = now
                selected = hand_selector.select(
                    hand_results.multi_hand_landmarks or (),
                    hand_results.multi_handedness or (),
                    cached_face_boxes,
                    now,
                )
                if selected is not None:
                    shown_landmarks = selected.landmarks
                    palm_safe = edge_gate.update(selected.palm_near_edge, now)
                    if palm_safe:
                        last_safe_hand_at = now
                        pose = palm_pose_estimator.update(
                            selected.landmarks,
                            camera_width,
                            camera_height,
                            now,
                        )
                        gestures_safe = gesture_edge_gate.update(
                            selected.fingertips_near_edge, now
                        )
                        if gestures_safe:
                            last_safe_gesture_at = now
                            raw_observation = observe_gestures(
                                selected.landmarks,
                                already_pressed=hand_controller.pinch_was_pressed,
                                dragging=hand_controller.pinch_dragging,
                            )
                            observation = gesture_history.update(raw_observation, now)
                            commands = hand_controller.update(
                                observation,
                                confidence=selected.confidence,
                                handedness=selected.handedness,
                                now=now,
                            )
                        else:
                            gesture_history.reset()
                            commands = hand_controller.set_gesture_warning(
                                selected.confidence,
                                selected.handedness,
                                release_actions=(
                                    now - last_safe_gesture_at
                                    >= HAND_TUNING.gesture_recovery_delay
                                ),
                                now=now,
                            )
                        _execute_commands(commands)
                        if hand_controller.pointer_motion_allowed:
                            current_cursor = (
                                mouse_controller.position()
                                if not cursor_mapper.anchored
                                else None
                            )
                            position = cursor_mapper.update(
                                pose,
                                current_cursor=current_cursor,
                            )
                            if position is not None:
                                mouse_controller.move_to(*position)
                        elif cursor_mapper.anchored:
                            cursor_mapper.reset(mouse_controller.position())
                            palm_pose_estimator.reset()
                    else:
                        cursor_mapper.reset(mouse_controller.position())
                        palm_pose_estimator.reset()
                        gesture_history.reset()
                        commands = hand_controller.set_edge_warning(
                            selected.confidence,
                            selected.handedness,
                            release_actions=(
                                now - last_safe_hand_at
                                >= HAND_TUNING.gesture_recovery_delay
                            ),
                            now=now,
                        )
                        _execute_commands(commands)
                else:
                    hand_controller.state.hand_visible = False
                    hand_controller.state.hand_confidence = 0.0
                    hand_controller.state.edge_warning = False
                    hand_controller.state.gesture_warning = False
                    shown_landmarks = None
                    cursor_mapper.reset(mouse_controller.position())
                    palm_pose_estimator.reset()
                    if now - last_safe_hand_at >= HAND_TUNING.gesture_recovery_delay:
                        _execute_commands(hand_controller.set_hand_missing(now))
                        gesture_history.reset()
                    if now - last_safe_hand_at >= HAND_TUNING.hand_memory_seconds:
                        edge_gate.reset()
                        gesture_edge_gate.reset()

                dashboard_state.mode = AppMode.HAND
                dashboard_state.camera = camera_service.status
                dashboard_state.hand = hand_controller.state
                dashboard_state.inverse = hand_inverse
                dashboard_state.scroll_speed = scroll_speed
                dashboard_state.processing_fps = processing_fps
                dashboard_state.latency_ms = (time.monotonic() - frame_started_at) * 1000.0
                image = dashboard_renderer.draw(
                    raw_image,
                    dashboard_state,
                    shown_landmarks,
                    hand_points,
                    now,
                )
            elif current_mode in ["heatmap", "cursor"]:
                image = resize_image(raw_image, TARGET_WIDTH, TARGET_HEIGHT)
                imageRGB = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                cv2.setMouseCallback(WINDOW_NAME, on_mouse, param=[image])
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
                    if gaze_tracker.HYBRID_MODE_ENABLED:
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
                    if gaze_tracker.HYBRID_MODE_ENABLED and hybrid_tracker:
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
                            if gaze_tracker.HYBRID_MODE_ENABLED and hybrid_tracker:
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
                window.show(image)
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
                elif (key == ord("s") or key == ord("S")) and current_mode == "heatmap":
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
    finally:
        mouse_controller.release_all()
        if calibrator is not None and calibrator.calibration_complete:
            calibrator.save_calibration()
        if floating_gaze_indicator is not None:
            floating_gaze_indicator.stop()
        camera_service.close()
        for model in (hands, face_mesh, pose):
            close = getattr(model, "close", None)
            if close:
                try:
                    close()
                except Exception:
                    pass
        cv2.destroyAllWindows()
    return 0

