from __future__ import annotations

import math
import time
from dataclasses import dataclass

import cv2

from ..config import CURSOR_TUNING, TRACKING_TUNING
from ..diagnostics import TrackingDiagnostics
from ..performance import FrameRateMeter, UniqueFrameRateMeter
from .controller import HandController, MouseCommand, PinchState
from .cursor import AbsolutePalmMapper, AdaptiveCursorSmoother, PalmPose, PalmPoseEstimator
from .fusion import PalmObservation, TrackingFusion
from .gestures import (
    GestureHistory,
    GestureObservation,
    PinchAvailability,
    observe_gestures,
    pinch_availability,
)
from .optical_flow import FlowEstimate, PalmOpticalFlow
from .session import HandSession, SessionUpdate, TrackingState
from .tracker import StableHandSelector


@dataclass(frozen=True)
class PipelineMetrics:
    camera_fps: float = 0.0
    source_fps: float = 0.0
    cursor_fps: float = 0.0
    landmark_fps: float = 0.0
    frame_age_ms: float = 0.0
    latency_ms: float = 0.0


@dataclass(frozen=True)
class HandPipelineOutput:
    cursor_position: tuple[int, int] | None
    commands: tuple[MouseCommand, ...]
    landmarks: object | None
    session: SessionUpdate
    metrics: PipelineMetrics
    flow_quality: float = 0.0


class HandTrackingPipeline:
    """Absolute cursor mapping refined on every unique camera frame."""

    def __init__(
        self,
        landmarker,
        cursor_mapper: AbsolutePalmMapper,
        controller: HandController | None = None,
        diagnostics: TrackingDiagnostics | None = None,
        work_zone=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
    ) -> None:
        self.landmarker = landmarker
        self.cursor_mapper = cursor_mapper
        self.controller = controller or HandController()
        self.diagnostics = diagnostics or TrackingDiagnostics()
        self.selector = StableHandSelector(work_zone)
        self.pose_estimator = PalmPoseEstimator()
        self.flow = PalmOpticalFlow()
        self.fusion = TrackingFusion()
        self.cursor_smoother = AdaptiveCursorSmoother()
        self.session = HandSession()
        self.gesture_history = GestureHistory()
        self.camera_meter = FrameRateMeter()
        self.source_meter = UniqueFrameRateMeter()
        self.cursor_meter = FrameRateMeter()
        self.landmark_meter = FrameRateMeter()
        self.last_landmark_timestamp = -1.0
        self.last_landmarks = None
        self.last_pose: PalmPose | None = None
        self.last_confidence = 0.0
        self.last_handedness = ""
        self.target_position: tuple[int, int] | None = None
        self.desired_motion_scale = 1.0
        self.motion_scale = 1.0
        self.motion_scale_updated_at: float | None = None
        self.last_enabled = self.controller.state.enabled
        self.previous_session_state = TrackingState.LOST
        self._latest_metrics = PipelineMetrics()
        self._metrics_updated_at = 0.0

    def reset(self, current_cursor: tuple[int, int] | None = None) -> None:
        self.selector.reset()
        self.pose_estimator.reset()
        self.flow.reset()
        self.fusion.reset()
        self.session.reset()
        self.gesture_history.reset()
        self.camera_meter.reset()
        self.source_meter.reset()
        self.cursor_meter.reset()
        self.landmark_meter.reset()
        self.cursor_mapper.reset(current_cursor)
        if current_cursor is not None:
            self.cursor_smoother.reset(*current_cursor)
        else:
            self.cursor_smoother = AdaptiveCursorSmoother()
        self.last_landmark_timestamp = -1.0
        self.last_landmarks = None
        self.last_pose = None
        self.last_confidence = 0.0
        self.last_handedness = ""
        self.target_position = None
        self.desired_motion_scale = 1.0
        self.motion_scale = 1.0
        self.motion_scale_updated_at = None
        self.previous_session_state = TrackingState.LOST

    def close(self) -> None:
        self.landmarker.close()
        self.diagnostics.flush()

    @staticmethod
    def _normalized_observation(
        selected,
        pose: PalmPose,
        width: int,
        height: int,
        timestamp: float,
    ) -> PalmObservation:
        return PalmObservation(
            timestamp=float(timestamp),
            x=pose.x / max(1, width),
            y=pose.y / max(1, height),
            scale=pose.scale / max(1.0, math.sqrt(width * height)),
            landmarks=selected.landmarks,
            confidence=selected.confidence,
            palm_safe=not selected.palm_near_edge,
            fingertips_safe=not selected.fingertips_near_edge,
            reanchor_required=pose.reanchor_required,
            half_width=pose.half_width / max(1, width),
            half_height=pose.half_height / max(1, height),
        )

    @staticmethod
    def _pixel_pose(observation: PalmObservation, width: int, height: int) -> PalmPose:
        return PalmPose(
            x=observation.x * width,
            y=observation.y * height,
            scale=observation.scale * math.sqrt(width * height),
            reanchor_required=observation.reanchor_required,
            half_width=observation.half_width * width,
            half_height=observation.half_height * height,
        )

    def _map_pose(
        self,
        pose: PalmPose,
        width: int,
        height: int,
        timestamp: float,
        allow_margin_update: bool,
    ) -> tuple[int, int]:
        map_pose = getattr(self.cursor_mapper, "map_pose", None)
        if map_pose is not None:
            return map_pose(
                pose,
                width,
                height,
                timestamp,
                allow_margin_update=allow_margin_update,
            )
        return self.cursor_mapper.seed_absolute(pose, width, height)

    def _target_near_edge(self) -> bool:
        if self.target_position is None:
            return False
        screen = self.cursor_mapper.screen
        normalized_x = (self.target_position[0] - screen.left) / max(1, screen.width - 1)
        normalized_y = (self.target_position[1] - screen.top) / max(1, screen.height - 1)
        return (
            normalized_x <= 0.15
            or normalized_x >= 0.85
            or normalized_y <= 0.15
            or normalized_y >= 0.85
        )

    def _gesture_motion_target(self, observation: GestureObservation) -> float:
        if self.controller.pinch_state in (PinchState.DRAGGING, PinchState.RELEASING):
            return CURSOR_TUNING.drag_move_scale
        if observation.pinch_ready or observation.pinch_pressed:
            return CURSOR_TUNING.click_precision_move_scale
        return 1.0

    def _smooth_motion_scale(self, timestamp: float) -> float:
        if self.motion_scale_updated_at is None:
            self.motion_scale_updated_at = timestamp
            self.motion_scale = self.desired_motion_scale
            return self.motion_scale
        dt = max(0.001, min(0.1, timestamp - self.motion_scale_updated_at))
        self.motion_scale_updated_at = timestamp
        seconds = (
            CURSOR_TUNING.motion_scale_slow_seconds
            if self.desired_motion_scale < self.motion_scale
            else CURSOR_TUNING.motion_scale_restore_seconds
        )
        alpha = 1.0 - math.exp(-dt / max(0.001, seconds))
        self.motion_scale += (self.desired_motion_scale - self.motion_scale) * alpha
        return self.motion_scale

    def _metrics(
        self,
        now: float,
        captured_at: float,
        frame_started_at: float,
        camera_fps: float,
        source_fps: float,
        cursor_fps: float,
        landmark_fps: float,
    ) -> PipelineMetrics:
        if now - self._metrics_updated_at >= 0.25 or self._metrics_updated_at == 0.0:
            self._metrics_updated_at = now
            self._latest_metrics = PipelineMetrics(
                camera_fps=camera_fps,
                source_fps=source_fps,
                cursor_fps=cursor_fps,
                landmark_fps=landmark_fps,
                frame_age_ms=max(0.0, (frame_started_at - captured_at) * 1000.0),
                latency_ms=max(0.0, (now - captured_at) * 1000.0),
            )
        return self._latest_metrics

    def process(
        self,
        frame,
        captured_at: float,
        current_cursor: tuple[int, int],
        face_boxes=(),
        now: float | None = None,
    ) -> HandPipelineOutput:
        if current_cursor is None:
            current_cursor = (
                self.cursor_mapper.screen.left + self.cursor_mapper.screen.width // 2,
                self.cursor_mapper.screen.top + self.cursor_mapper.screen.height // 2,
            )
        frame_started_at = time.monotonic() if now is None else float(now)
        timestamp = float(captured_at)
        source_height, source_width = frame.shape[:2]
        if source_width > TRACKING_TUNING.working_max_width:
            resize_scale = TRACKING_TUNING.working_max_width / source_width
            working_frame = cv2.resize(
                frame,
                (
                    TRACKING_TUNING.working_max_width,
                    max(1, int(round(source_height * resize_scale))),
                ),
                interpolation=cv2.INTER_AREA,
            )
        else:
            working_frame = frame
        height, width = working_frame.shape[:2]

        camera_fps = self.camera_meter.tick(timestamp)
        source_fps = self.source_meter.tick(working_frame, timestamp)
        commands: list[MouseCommand] = []
        cursor_position: tuple[int, int] | None = None
        landmark_fps = self._latest_metrics.landmark_fps
        selected = None
        acquisition: SessionUpdate | None = None
        availability = PinchAvailability.UNAVAILABLE

        # Move the previous exact pose to this camera frame first. The motion
        # is short-lived and is replaced by every new MediaPipe observation.
        flow_estimate = self.flow.update(working_frame, timestamp)
        fusion_update = self.fusion.apply_flow(flow_estimate)

        self.landmarker.submit(working_frame, timestamp)
        packet = self.landmarker.latest(self.last_landmark_timestamp)
        if packet is not None:
            self.last_landmark_timestamp = packet.source_timestamp
            landmark_fps = self.landmark_meter.tick(packet.source_timestamp)
            selected = self.selector.select(
                [hand.landmarks for hand in packet.hands],
                [hand.handedness for hand in packet.hands],
                face_boxes,
                packet.source_timestamp,
            )
            if selected is not None:
                pose = self.pose_estimator.update(
                    selected.landmarks,
                    width,
                    height,
                    packet.source_timestamp,
                )
                exact_observation = self._normalized_observation(
                    selected,
                    pose,
                    width,
                    height,
                    packet.source_timestamp,
                )
                fusion_update = self.fusion.accept_landmark(exact_observation, timestamp)
                current_observation = fusion_update.pose or exact_observation
                flow_seeded = self.flow.seed(
                    working_frame,
                    current_observation.landmarks,
                    timestamp,
                )
                self.fusion.last_flow_timestamp = timestamp
                flow_estimate = FlowEstimate(
                    timestamp=timestamp,
                    reliable=flow_seeded,
                    tracked_points=(
                        int(self.flow.previous_points.shape[0])
                        if flow_seeded and self.flow.previous_points is not None
                        else 0
                    ),
                    inlier_ratio=1.0 if flow_seeded else 0.0,
                    forward_backward_error=0.0 if flow_seeded else float("inf"),
                )

                # The exact pose has been propagated to the current frame, so
                # session age starts now rather than at the older source frame.
                acquisition = self.session.observe_landmark(timestamp, palm_safe=True)
                self.last_confidence = selected.confidence
                self.last_handedness = selected.handedness
                availability = pinch_availability(selected.landmarks)
                raw_observation = observe_gestures(
                    selected.landmarks,
                    already_pressed=self.controller.pinch_was_pressed,
                    dragging=self.controller.pinch_dragging,
                )
                if acquisition.state == TrackingState.TRACKED:
                    stable_observation = self.gesture_history.update(
                        raw_observation,
                        timestamp,
                    )
                    commands.extend(
                        self.controller.update(
                            stable_observation,
                            selected.confidence,
                            selected.handedness,
                            timestamp,
                            allow_new_actions=True,
                            pinch_available=availability == PinchAvailability.FULL,
                        )
                    )
                self.desired_motion_scale = self._gesture_motion_target(raw_observation)

        current_observation = self.fusion.current
        self.last_landmarks = (
            current_observation.landmarks if current_observation is not None else None
        )
        if current_observation is not None:
            self.last_pose = self._pixel_pose(current_observation, width, height)

        session_update = self.session.update(
            timestamp,
            flow_valid=flow_estimate.reliable,
            palm_safe=not fusion_update.hold_required,
        )
        force_position = False
        if acquisition is not None and acquisition.started:
            self.cursor_mapper.reset(current_cursor)
            self.target_position = None

        if (
            current_observation is not None
            and session_update.cursor_allowed
            and not fusion_update.hold_required
        ):
            pinch_active = self.controller.pinch_state != PinchState.OPEN
            self.target_position = self._map_pose(
                self.last_pose,
                width,
                height,
                timestamp,
                allow_margin_update=not pinch_active and not self._target_near_edge(),
            )
            if acquisition is not None and acquisition.started:
                self.cursor_smoother.reset(*self.target_position, now=timestamp)
                cursor_position = self.target_position
                force_position = True

        if session_update.state == TrackingState.LOST:
            if (
                session_update.became_lost
                or self.previous_session_state != TrackingState.LOST
                or self.controller.state.mouse_pressed
            ):
                commands.extend(self.controller.set_hand_missing(timestamp))
                self.gesture_history.reset()
                self.selector.reset()
                self.pose_estimator.reset()
                self.flow.reset()
                self.fusion.reset()
                self.cursor_mapper.reset(current_cursor)
                self.cursor_smoother.reset(*current_cursor, now=timestamp)
                self.target_position = None
                self.last_pose = None
                self.last_landmarks = None
                self.desired_motion_scale = 1.0
                self.motion_scale = 1.0
                self.motion_scale_updated_at = timestamp
        elif session_update.state == TrackingState.PREDICTED:
            commands.extend(
                self.controller.set_predicted(
                    self.last_confidence,
                    self.last_handedness,
                    timestamp,
                )
            )
        elif session_update.state == TrackingState.HOLD:
            if self.previous_session_state != TrackingState.HOLD:
                self.cursor_smoother.reset(*current_cursor, now=timestamp)
            commands.extend(
                self.controller.set_tracking_hold(
                    self.last_confidence,
                    self.last_handedness,
                    timestamp,
                )
            )
        elif selected is not None and availability != PinchAvailability.FULL:
            commands.extend(
                self.controller.set_gesture_warning(
                    self.last_confidence,
                    self.last_handedness,
                    release_actions=False,
                    now=timestamp,
                )
            )

        if self.controller.state.enabled != self.last_enabled:
            self.last_enabled = self.controller.state.enabled
            self.cursor_smoother.reset(*current_cursor, now=timestamp)

        motion_scale = self._smooth_motion_scale(timestamp)
        if (
            not force_position
            and self.controller.pointer_motion_allowed
            and session_update.cursor_allowed
            and self.target_position is not None
        ):
            cursor_position = self.cursor_smoother.update(
                self.target_position[0],
                self.target_position[1],
                timestamp,
                movement_scale=motion_scale,
            )

        cursor_active = session_update.cursor_allowed and self.target_position is not None
        cursor_fps = (
            self.cursor_meter.tick(timestamp)
            if cursor_active
            else self._latest_metrics.cursor_fps
        )
        metrics = self._metrics(
            time.monotonic() if now is None else frame_started_at,
            timestamp,
            frame_started_at,
            camera_fps,
            source_fps,
            cursor_fps,
            landmark_fps,
        )
        self.previous_session_state = session_update.state
        self.controller.state.tracking_state = session_update.state.value
        self.controller.state.session_id = session_update.session_id
        self.controller.state.flow_quality = flow_estimate.quality
        if cursor_position is not None:
            self.controller.state.cursor_x, self.controller.state.cursor_y = cursor_position

        palm_x = current_observation.x if current_observation is not None else None
        palm_y = current_observation.y if current_observation is not None else None
        palm_scale = current_observation.scale if current_observation is not None else None
        self.diagnostics.record(
            timestamp=timestamp,
            state=session_update.state.value,
            session_id=session_update.session_id,
            landmark_timestamp=(packet.source_timestamp if packet is not None else None),
            flow_points=flow_estimate.tracked_points,
            flow_quality=flow_estimate.quality,
            flow_fb_error=flow_estimate.forward_backward_error,
            palm_x=palm_x,
            palm_y=palm_y,
            palm_scale=palm_scale,
            cursor_position=cursor_position,
            commands=[command.type.value for command in commands],
            camera_fps=metrics.camera_fps,
            source_fps=metrics.source_fps,
            cursor_fps=metrics.cursor_fps,
            landmark_fps=metrics.landmark_fps,
            frame_age_ms=metrics.frame_age_ms,
            latency_ms=metrics.latency_ms,
        )
        return HandPipelineOutput(
            cursor_position,
            tuple(commands),
            self.last_landmarks,
            session_update,
            metrics,
            flow_estimate.quality,
        )
