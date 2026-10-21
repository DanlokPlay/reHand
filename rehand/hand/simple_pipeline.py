from __future__ import annotations

import math
import threading
from dataclasses import replace
from ..clock import monotonic

import cv2

from ..config import TRACKING_TUNING
from ..performance import FrameRateMeter
from .controller import CommandType, HandController
from .cursor import AdaptiveCursorSmoother, PalmPoseEstimator
from .gesture_engine import GestureEngine
from .pinch_pointer import PinchPointerGuard
from .pinch_model import apply_prediction, features
from .gestures import observe_gestures
from .results import HandPipelineOutput, PipelineMetrics
from .session import HandSession, SessionUpdate, TrackingState
from .geometry import edge_quality, handedness_label, visible_palm_support
from .contact_continuity import ContactContinuity
from .finger_input import FingerInput


class SimpleHandPipeline:
    """Selected raw-palm pipeline; model calls never hold its state lock."""

    def __init__(self, landmarker, cursor_mapper, controller=None, *, clock=monotonic,
                 visible_contact=False):
        self.landmarker = landmarker
        self.visible_contact = bool(visible_contact)
        self.allow_partial_palm = bool(getattr(landmarker, 'allow_partial_palm', False))
        self.cursor_mapper = cursor_mapper
        self.controller = controller if controller is not None else HandController()
        self.controller.require_measured_drag_release = bool(getattr(
            landmarker, 'require_measured_drag_release', self.controller.require_measured_drag_release))
        self.controller.preserve_drag_on_finger_loss = bool(getattr(
            landmarker, 'preserve_drag_on_finger_loss', False))
        self.contact_continuity = ContactContinuity()
        self.finger_input = FingerInput()
        self.finger_display = None
        self._gesture_hand = None
        self.clock = clock
        self.lock = threading.RLock()
        self.session = HandSession()
        self.pose_estimator = PalmPoseEstimator()
        self.gesture_engine = GestureEngine()
        self.pinch_pointer = PinchPointerGuard(cursor_mapper.screen)
        self.drag_release = 30
        self.pinch_model = None
        self.pinch_calibration = None
        self.pinch_probability = None
        self.pinch_measured = self.pinch_available = False
        self.hand_size_pixels = 0.0
        self.cursor_smoother = AdaptiveCursorSmoother()
        self.camera_meter = FrameRateMeter()
        self.landmark_meter = FrameRateMeter()
        self.cursor_meter = FrameRateMeter()
        self.generation = 0
        self._closed = False
        self._model_calls = 0
        self._model_closed = False
        self._model_close_finished = threading.Event()
        self.last_timestamp = -1.0
        self.reset_at = -1.0
        self.was_lost = True
        self.target_position = None
        self.last_landmarks = None
        self.last_frame_at = None
        self.last_observation_at = None
        self.last_result_at = None
        self._frame_size = None
        self._visual_landmarks = None
        self._visual_observed_at = None
        self.scroll_reason = ''
        self._camera_fps = self._landmark_fps = self._cursor_fps = 0.0

    def _center(self):
        screen = self.cursor_mapper.screen
        return screen.left + screen.width // 2, screen.top + screen.height // 2

    def _reset_toggle(self):
        self.controller.v_progress = self.controller.v_release_progress = 0.0
        self.controller.v_waiting_for_release = False
        self.controller.state.v_progress = self.controller.state.v_release_progress = 0.0

    def reset(self, current_cursor=None, *, now=None):
        now = self.clock() if now is None else float(now)
        with self.lock:
            self.generation += 1
            self.reset_at = now
            self.last_timestamp = -1.0
            self.session.reset()
            self.pose_estimator.reset()
            self.gesture_engine.reset()
            self.contact_continuity.reset()
            self.finger_input = FingerInput(not_before=now)
            self.finger_display = None
            self._gesture_hand = None
            self.pinch_pointer.reset()
            invalidate = getattr(self.landmarker, 'invalidate', None)
            if invalidate is not None:
                invalidate()
            current_cursor = current_cursor if current_cursor is not None else self._center()
            self.cursor_mapper.reset(current_cursor)
            self.cursor_smoother.reset(*current_cursor, now=now)
            self.target_position = self.last_landmarks = None
            self.scroll_reason = ''
            self.pinch_probability = None
            self.pinch_measured = self.pinch_available = False
            self.hand_size_pixels = 0.0
            self.last_observation_at = self.last_frame_at = None
            self.last_result_at = None
            self._frame_size = None
            self._visual_landmarks = self._visual_observed_at = None
            self.was_lost = True
            self.controller.set_hand_missing(now)
            self._reset_toggle()
            self.controller.last_update_at = None
            for meter in (self.camera_meter, self.landmark_meter, self.cursor_meter):
                meter.reset()
            self._camera_fps = self._landmark_fps = self._cursor_fps = 0.0

    def _finish_model_call(self):
        close = False
        with self.lock:
            self._model_calls -= 1
            if self._closed and not self._model_calls and not self._model_closed:
                self._model_closed = close = True
        if close:
            self._close_model()

    def _close_model(self):
        try:
            self.landmarker.close()
        finally:
            self._model_close_finished.set()

    def wait_closed(self, timeout=None):
        start = monotonic()
        if not self._model_close_finished.wait(timeout):
            return False
        wait = getattr(self.landmarker, 'wait_closed', None)
        remaining = None if timeout is None else max(0, timeout-(monotonic()-start))
        return True if wait is None else wait(remaining)

    def close(self):
        close = False
        with self.lock:
            if self._closed:
                return
            self.reset(now=self.clock())
            self._closed = True
            self.generation += 1
            self.target_position = self.last_landmarks = None
            if not self._model_calls and not self._model_closed:
                self._model_closed = close = True
        if close:
            self._close_model()

    def _select(self, packet):
        if packet is None:
            return None
        for hand in packet.hands:
            try:
                points = hand.landmarks.landmark
                valid = len(points) == 21 and all(math.isfinite(value) for point in points
                                                  for value in (point.x, point.y, point.z))
                supported = (visible_palm_support(hand.landmarks) if self.allow_partial_palm else
                             not edge_quality(hand.landmarks).palm_near_edge)
                if valid and supported:
                    return hand
            except (AttributeError, TypeError, ValueError):
                continue
        return None

    def _update_session(self, now, current_cursor):
        update = self.session.update(now, flow_valid=False)
        commands = []
        if update.state == TrackingState.LOST:
            had_press = self.controller.state.mouse_pressed
            commands.extend(self.controller.set_hand_missing(now))
            if not self.was_lost or had_press:
                self.generation += 1
                self.pose_estimator.reset()
                self.gesture_engine.reset()
                self.contact_continuity.reset()
                self.finger_input = FingerInput(not_before=now)
                self.finger_display = None
                self._gesture_hand = None
                addons = getattr(self.landmarker,'addons',None)
                if addons is not None: addons.invalidate()
                self.pinch_pointer.reset()
                self._reset_toggle()
                self.cursor_mapper.reset(current_cursor)
                self.cursor_smoother.reset(*current_cursor, now=now)
                self.target_position = self.last_landmarks = None
        elif update.state == TrackingState.HOLD:
            # A normal result interval plus inference latency can briefly
            # exceed the input freshness limit. Keep only the click memory
            # through that gap; this never authorizes stale mouse input.
            last_sample = self.session.last_landmark_at
            if last_sample is None or now-last_sample > TRACKING_TUNING.predicted_landmark_age:
                self.pinch_pointer.cancel_click_pair()
            commands.extend(self.controller.set_tracking_hold(0.0, "", now))
        self.was_lost = update.state == TrackingState.LOST
        self.controller.state.tracking_state = update.state.value
        self.controller.state.session_id = update.session_id
        return update, commands

    def recognition_fps(self, now=None):
        now = self.clock() if now is None else float(now)
        with self.lock:
            # Display activity over the FPS window, independently of whether
            # a landmark is still fresh enough to authorize mouse input.
            if self.last_result_at is None or not 0 <= now-self.last_result_at <= self.landmark_meter.window_seconds:
                return 0.0
            return self._landmark_fps

    def visual_landmarks(self, now=None):
        now = self.clock() if now is None else float(now)
        with self.lock:
            if self._visual_observed_at is None or not 0 <= now-self._visual_observed_at <= TRACKING_TUNING.visual_landmark_age:
                return None
            return self._visual_landmarks

    def _output(self, update, commands, now, position=None):
        frame_age = max(0.0, now - self.last_frame_at) if self.last_frame_at is not None else 0.0
        observation_age = max(0.0, now - self.last_observation_at) if self.last_observation_at is not None else 0.0
        source_fresh = self.last_frame_at is not None and frame_age <= TRACKING_TUNING.lost_after
        hand_fresh = self.last_observation_at is not None and observation_age <= TRACKING_TUNING.tracked_landmark_age
        metrics = PipelineMetrics(
            camera_fps=self._camera_fps if source_fresh else 0.0,
            source_fps=self._camera_fps if source_fresh else 0.0,
            cursor_fps=self._cursor_fps if source_fresh and hand_fresh and self.controller.pointer_motion_allowed else 0.0,
            landmark_fps=self.recognition_fps(now) if source_fresh else 0.0,
            frame_age_ms=frame_age * 1000, latency_ms=observation_age * 1000,
        )
        return HandPipelineOutput(position, tuple(commands), self.last_landmarks if hand_fresh else None,
                                  update, metrics, observation_timestamp=self.last_observation_at,
                                  generation=self.generation, enabled=self.controller.state.enabled,
                                  gesture_timestamp=self.finger_input.at if self.finger_input.external else None)

    def poll(self, now=None, current_cursor=None):
        live_clock = now is None
        now = self.clock() if now is None else float(now)
        current_cursor = current_cursor if current_cursor is not None else self._center()
        with self.lock:
            generation, after = self.generation, self.last_timestamp
            has_frame = self._frame_size is not None and not self._closed
        packet = self.landmarker.latest(after) if has_frame else None
        with self.lock:
            if live_clock:
                now = self.clock()
            if self._closed or generation != self.generation:
                packet = None
            return self._consume_packet(packet, now, current_cursor)

    def record_cursor_movement(self, now=None):
        with self.lock:
            self._cursor_fps = self.cursor_meter.tick(self.clock() if now is None else now)

    def submit_frame(self, frame, captured_at, now=None, *, working_max_width=None):
        """Publish a frame without consuming results or changing gesture state."""
        timestamp = float(captured_at)
        current_time = self.clock() if now is None else float(now)
        if not math.isfinite(timestamp) or not math.isfinite(current_time):
            raise ValueError("Некорректное время кадра")
        with self.lock:
            if self._closed:
                return False
            generation = self.generation
            valid = (self.reset_at <= timestamp <= current_time + 1e-6
                     and current_time-timestamp <= TRACKING_TUNING.lost_after)
            if not valid:
                return False
            self._model_calls += 1
        try:
            height, width = frame.shape[:2]
            maximum = TRACKING_TUNING.working_max_width if working_max_width is None else working_max_width
            if width > maximum and not getattr(self.landmarker, 'owns_frame_resize', False):
                scale = maximum / width
                frame = cv2.resize(frame, (maximum, max(1, round(height * scale))),
                                   interpolation=cv2.INTER_AREA)
            height, width = frame.shape[:2]
            with self.lock:
                if self._closed or generation != self.generation:
                    return False
                self._frame_size = (width,height)
                if self.last_frame_at is None or timestamp > self.last_frame_at:
                    self.last_frame_at = timestamp
                    self._camera_fps = self.camera_meter.tick(timestamp)
            self.landmarker.submit(frame, timestamp)
            return True
        finally:
            self._finish_model_call()

    def process(self, frame, captured_at, current_cursor, face_boxes=(), now=None, *, working_max_width=None):
        # Standalone adapter for replay/testing. Production consumes and applies
        # results together under HandInputRuntime's lock via process_frame().
        self.submit_frame(frame, captured_at, now, working_max_width=working_max_width)
        return self.poll(now, current_cursor)

    def _observe_input(self, hand, observed_at, current_time, width, height, *, primary=True):
        commands = []
        measured = observe_gestures(hand.landmarks, frame_aspect=width / height,
                                      already_pressed=self.controller.pinch_was_pressed,
                                      dragging=self.controller.pinch_dragging,
                                      drag_release=self.drag_release,
                                      world_landmarks=getattr(hand, 'world_landmarks', None),
                                      visible_contact=self.visible_contact)
        addons = getattr(self.landmarker,'addons',None)
        decision = self.finger_input.update(measured,addons,hand.landmarks,observed_at,current_time,
            (width,height),pressed=self.controller.pinch_was_pressed,
            dragging=self.controller.pinch_dragging,drag_release=self.drag_release)
        measured = decision.observation
        self.finger_display = decision.display
        if (self.controller.preserve_drag_on_finger_loss and not self.visible_contact
                and not self.finger_input.external):
            measured = self.contact_continuity.update(measured, hand.landmarks,
                observed_at, width/height, held=self.controller.state.mouse_pressed)
        vector = (features(hand.landmarks, getattr(hand,'world_landmarks',None), width/height)
                  if self.pinch_model is not None or self.pinch_calibration is not None else None)
        if primary and self.pinch_calibration is not None:
            self.pinch_calibration.sample(vector,observed_at,image=hand.landmarks,
                world=getattr(hand,'world_landmarks',None),aspect=width/height)
        self.pinch_probability = self.pinch_model.probability(vector) if self.pinch_model is not None else None
        measured = apply_prediction(measured,self.pinch_probability,
            already_pressed=self.controller.pinch_was_pressed,dragging=self.controller.pinch_dragging,
            drag_release=self.drag_release,required=self.pinch_model is not None)
        self.pinch_measured, self.pinch_available = measured.pinch_pressed, measured.pinch_available
        points = hand.landmarks.landmark
        self.hand_size_pixels = min((max(p.x for p in points)-min(p.x for p in points))*width,
                                    (max(p.y for p in points)-min(p.y for p in points))*height)
        self.scroll_reason = measured.scroll_reason
        if decision.update:
            # Contact timing belongs to the finger frame, not the newer palm.
            action_at = (self.finger_input.at if self.finger_input.external and decision.display is not None
                         else current_time if self.finger_input.external else observed_at)
            observation = self.gesture_engine.update(measured, action_at)
            commands.extend(self.controller.update(observation, 0.0, handedness_label(hand.handedness), action_at,
                                                    pinch_available=observation.pinch_available,
                                                    preserve_pending=self.finger_input.external))
            if self.finger_input.external and self.controller.scroll_supported:
                self.controller.last_scroll_sample_at = self.finger_input.at
        return measured, commands

    def _pointer_position(self, measured, commands, motion_at, current_cursor, *, started=False):
        position = None
        if self.controller.pointer_motion_allowed:
            motion_measurement = measured
            if self.controller.pinch_rearm_required:
                # A rejected contact must not freeze the palm through the
                # pointer's pending-click anchor while actions are disarmed.
                motion_measurement = replace(measured, pinch_available=False,
                    pinch_pressed=False, pinch_ready=False, pinch_released=False)
            elif (self.controller.preserve_drag_on_finger_loss
                    and self.controller.state.mouse_pressed and not measured.pinch_available):
                # Only the existing button may follow a fresh palm. This
                # movement-only signal never enters gesture recognition.
                motion_measurement = replace(measured, pinch_pressed=True,
                    pinch_released=False, pinch_available=True)
            motion = self.pinch_pointer.update(self.target_position, current_cursor, motion_measurement,
                                               self.controller.pinch_state, motion_at,
                                               clicked=any(c.type == CommandType.CLICK for c in commands))
            if motion.reanchor:
                self.cursor_smoother.reset(*motion.target, now=motion_at)
            position = motion.target if motion.held or started else self.cursor_smoother.update(
                *motion.target, now=motion_at, movement_scale=motion.scale,
                precise=self.controller.pinch_dragging)
        else:
            self.pinch_pointer.cancel_click_pair()
        if position is not None:
            self.controller.state.cursor_x, self.controller.state.cursor_y = position
        return position

    def _consume_packet(self, packet, current_time, current_cursor):
        width, height = self._frame_size or (1, 1)
        timestamp = self.last_frame_at if self.last_frame_at is not None else -math.inf
        pending_commands = []
        if (self.session.last_usable_at is not None
                and current_time - self.session.last_usable_at > TRACKING_TUNING.lost_after):
            # Expire the old session before a returning hand can refresh it.
            _, pending_commands = self._update_session(current_time, current_cursor)
        selected, acquisition = None, None
        if packet is not None:
            packet_time = float(packet.source_timestamp)
            if (math.isfinite(packet_time) and self.reset_at <= packet_time <= timestamp + 1e-6
                    and packet_time > self.last_timestamp):
                self.last_timestamp = packet_time
                # A new result must renew wheel authorization explicitly.
                # An empty/invalid hand result stops interpolation immediately.
                self.controller.scroll_supported = False
                completed_at = packet.completed_at if packet.completed_at is not None else current_time
                if (math.isfinite(completed_at) and self.reset_at <= completed_at <= current_time+1e-6
                        and (self.last_result_at is None or completed_at > self.last_result_at)):
                    self.last_result_at = completed_at
                    self._landmark_fps = self.landmark_meter.tick(completed_at)
                visual = self._select(packet)
                if visual is None:
                    self._gesture_hand = None
                    self.pinch_pointer.cancel_click_pair()
                if visual is not None and 0 <= current_time-packet_time <= TRACKING_TUNING.visual_landmark_age:
                    self._visual_landmarks = visual.landmarks
                    self._visual_observed_at = packet_time
                if 0 <= current_time - packet_time <= TRACKING_TUNING.predicted_landmark_age:
                    selected = visual
                    if selected is not None:
                        acquisition = self.session.observe_landmark(packet_time)
                        self.last_observation_at = packet_time
                        self.last_landmarks = selected.landmarks
        update, commands = self._update_session(current_time, current_cursor)
        commands = pending_commands + commands
        position = None
        if selected is not None and update.state == TrackingState.TRACKED:
            pose = self.pose_estimator.update(selected.landmarks, width, height, packet_time)
            self.target_position = self.cursor_mapper.map_pose(pose, width, height, packet_time)
            started = acquisition is not None and acquisition.started
            if started:
                self.generation += 1
                self.cursor_smoother.reset(*self.target_position, now=packet_time)
            before_enabled = self.controller.state.enabled
            self._gesture_hand = selected
            measured, input_commands = self._observe_input(selected, packet_time, current_time, width, height)
            commands.extend(input_commands)
            if before_enabled != self.controller.state.enabled:
                self.generation += 1
                self.pinch_pointer.reset()
            position = self._pointer_position(measured, commands,
                current_time if self.finger_input.external else packet_time, current_cursor, started=started)
        elif update.state == TrackingState.TRACKED and self._gesture_hand is not None:
            addons = getattr(self.landmarker, 'addons', None)
            if addons is not None and addons.samples()[0]:
                # The refiner can finish between primary packets. Consume it at
                # the regular input poll, while the current palm is still fresh.
                before_enabled = self.controller.state.enabled
                previous_finger_at = self.finger_input.at
                measured, input_commands = self._observe_input(self._gesture_hand, self.last_observation_at,
                    current_time, width, height, primary=False)
                commands.extend(input_commands)
                if before_enabled != self.controller.state.enabled:
                    self.generation += 1
                    self.pinch_pointer.reset()
                if self.finger_input.at>previous_finger_at or input_commands:
                    position = self._pointer_position(measured,commands,current_time,current_cursor)
        return self._output(update, commands, current_time, position)
