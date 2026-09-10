from __future__ import annotations

import math
import time
from dataclasses import dataclass
from types import SimpleNamespace

import cv2

from ..config import TRACKING_TUNING
from ..diagnostics import TrackingDiagnostics
from ..performance import FrameRateMeter
from .controller import HandController, MouseCommand
from .cursor import PalmPose, PalmPoseEstimator, RelativeCursorMapper
from .filtering import OneEuroPointFilter
from .fusion import PalmObservation, TrackingFusion
from .gestures import GestureHistory, observe_gestures
from .optical_flow import FlowEstimate, PalmOpticalFlow
from .session import HandSession, SessionUpdate, TrackingState
from .tracker import StableHandSelector


@dataclass(frozen=True)
class PipelineMetrics:
    camera_fps: float = 0.0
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


def _copy_landmarks_for_pose(hand_landmarks, source: PalmObservation, target: PalmObservation):
    ratio = target.scale / max(1e-6, source.scale)
    points = []
    for point in hand_landmarks.landmark:
        points.append(
            SimpleNamespace(
                x=target.x + (float(point.x) - source.x) * ratio,
                y=target.y + (float(point.y) - source.y) * ratio,
                z=float(getattr(point, "z", 0.0)) * ratio,
            )
        )
    return SimpleNamespace(landmark=points)


class HandTrackingPipeline:
    """Dual-rate hand pipeline: landmarks refine, optical flow moves every frame."""

    def __init__(
        self,
        landmarker,
        cursor_mapper: RelativeCursorMapper,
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
        self.session = HandSession()
        self.position_filter = OneEuroPointFilter()
        self.gesture_history = GestureHistory()
        self.camera_meter = FrameRateMeter()
        self.cursor_meter = FrameRateMeter()
        self.landmark_meter = FrameRateMeter()
        self.last_landmark_timestamp = -1.0
        self.last_landmarks = None
        self.last_confidence = 0.0
        self.last_handedness = ""
        self.last_enabled = self.controller.state.enabled
        self.motor_seed_needed = True
        self._latest_metrics = PipelineMetrics()
        self._metrics_updated_at = 0.0

    def reset(self, current_cursor: tuple[int, int] | None = None) -> None:
        self.selector.reset()
        self.pose_estimator.reset()
        self.flow.reset()
        self.fusion.reset()
        self.session.reset()
        self.position_filter.reset()
        self.gesture_history.reset()
        self.cursor_mapper.reset(current_cursor)
        self.last_landmark_timestamp = -1.0
        self.last_landmarks = None
        self.last_confidence = 0.0
        self.last_handedness = ""
        self.motor_seed_needed = True

    def close(self) -> None:
        self.landmarker.close()
        self.diagnostics.flush()

    @staticmethod
    def _normalized_observation(selected, pose: PalmPose, width: int, height: int, timestamp: float):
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
        )

    @staticmethod
    def _pixel_pose(observation: PalmObservation, width: int, height: int) -> PalmPose:
        return PalmPose(
            x=observation.x * width,
            y=observation.y * height,
            scale=observation.scale * math.sqrt(width * height),
            reanchor_required=observation.reanchor_required,
        )

    def _metrics(
        self,
        now: float,
        captured_at: float,
        frame_started_at: float,
        camera_fps: float,
        cursor_fps: float,
        landmark_fps: float,
    ) -> PipelineMetrics:
        if now - self._metrics_updated_at >= 0.25 or self._metrics_updated_at == 0.0:
            self._metrics_updated_at = now
            self._latest_metrics = PipelineMetrics(
                camera_fps=camera_fps,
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
        frame_started_at = time.monotonic() if now is None else float(now)
        timestamp = float(captured_at)
        source_height, source_width = frame.shape[:2]
        if source_width > TRACKING_TUNING.working_max_width:
            scale = TRACKING_TUNING.working_max_width / source_width
            working_frame = cv2.resize(
                frame,
                (TRACKING_TUNING.working_max_width, max(1, int(round(source_height * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            working_frame = frame
        height, width = working_frame.shape[:2]
        camera_fps = self.camera_meter.tick(timestamp)
        commands: list[MouseCommand] = []
        cursor_position: tuple[int, int] | None = None

        flow_estimate = self.flow.update(working_frame, timestamp)
        fusion_update = self.fusion.apply_flow(flow_estimate)

        self.landmarker.submit(working_frame, timestamp)
        packet = self.landmarker.latest(self.last_landmark_timestamp)
        new_landmark = packet is not None
        landmark_fps = 0.0
        selected = None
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
                observation = self._normalized_observation(
                    selected,
                    pose,
                    width,
                    height,
                    packet.source_timestamp,
                )
                fusion_update = self.fusion.accept_landmark(observation, timestamp)
                current_observation = fusion_update.pose or observation
                transformed = _copy_landmarks_for_pose(
                    selected.landmarks,
                    observation,
                    current_observation,
                )
                flow_seeded = self.flow.seed(working_frame, transformed, timestamp)
                self.fusion.last_flow_timestamp = timestamp
                session_started = self.session.observe_landmark(
                    packet.source_timestamp,
                    palm_safe=observation.palm_safe,
                )
                self.last_landmarks = selected.landmarks
                self.last_confidence = selected.confidence
                self.last_handedness = selected.handedness
                if session_started.started:
                    self.motor_seed_needed = True
                if fusion_update.hold_required or observation.reanchor_required:
                    self.cursor_mapper.reanchor(
                        self._pixel_pose(current_observation, width, height)
                    )
                flow_estimate = FlowEstimate(
                    timestamp,
                    reliable=flow_seeded,
                    tracked_points=(self.flow.previous_points.shape[0] if flow_seeded else 0),
                    inlier_ratio=1.0 if flow_seeded else 0.0,
                    forward_backward_error=0.0 if flow_seeded else float("inf"),
                )

        current_observation = self.fusion.current
        palm_safe = current_observation.palm_safe if current_observation is not None else False
        session_update = self.session.update(
            timestamp,
            flow_valid=flow_estimate.reliable,
            palm_safe=palm_safe,
        )

        if selected is not None and session_update.state != TrackingState.LOST:
            raw_observation = observe_gestures(
                selected.landmarks,
                already_pressed=self.controller.pinch_was_pressed,
                dragging=self.controller.pinch_dragging,
            )
            stable_observation = self.gesture_history.update(raw_observation, timestamp)
            gestures_allowed = (
                session_update.new_gestures_allowed
                and not selected.fingertips_near_edge
                and not fusion_update.hold_required
            )
            commands.extend(
                self.controller.update(
                    stable_observation,
                    selected.confidence,
                    selected.handedness,
                    timestamp,
                    allow_new_actions=gestures_allowed,
                )
            )
        if session_update.state == TrackingState.LOST:
            if session_update.became_lost or self.controller.state.mouse_pressed:
                commands.extend(self.controller.set_hand_missing(timestamp))
                self.gesture_history.reset()
                self.flow.reset()
                self.fusion.reset()
                self.pose_estimator.reset()
                self.cursor_mapper.reset(current_cursor)
                self.position_filter.reset()
                self.motor_seed_needed = True
                self.last_landmarks = None
        elif session_update.state == TrackingState.PREDICTED:
            commands.extend(
                self.controller.set_predicted(
                    self.last_confidence,
                    self.last_handedness,
                    timestamp,
                )
            )
        elif session_update.state == TrackingState.HOLD:
            commands.extend(
                self.controller.set_tracking_hold(
                    self.last_confidence,
                    self.last_handedness,
                    timestamp,
                )
            )
        elif selected is not None and selected.fingertips_near_edge:
            commands.extend(
                self.controller.set_gesture_warning(
                    selected.confidence,
                    selected.handedness,
                    release_actions=False,
                    now=timestamp,
                )
            )

        if self.controller.state.enabled != self.last_enabled:
            self.last_enabled = self.controller.state.enabled
            self.motor_seed_needed = self.controller.state.enabled
            self.cursor_mapper.reset(current_cursor)
            self.position_filter.reset()

        if current_observation is not None:
            raw_pixel_pose = self._pixel_pose(current_observation, width, height)
            if self.controller.pointer_motion_allowed and session_update.cursor_allowed:
                if self.motor_seed_needed:
                    cursor_position = self.cursor_mapper.seed_absolute(
                        raw_pixel_pose,
                        width,
                        height,
                    )
                    self.position_filter.reset(
                        raw_pixel_pose.x,
                        raw_pixel_pose.y,
                        timestamp,
                    )
                    self.motor_seed_needed = False
                elif not fusion_update.hold_required:
                    filtered_x, filtered_y = self.position_filter.update(
                        raw_pixel_pose.x,
                        raw_pixel_pose.y,
                        timestamp,
                    )
                    cursor_position = self.cursor_mapper.update(
                        PalmPose(
                            filtered_x,
                            filtered_y,
                            raw_pixel_pose.scale,
                            raw_pixel_pose.reanchor_required,
                        )
                    )
            elif self.cursor_mapper.anchored:
                self.cursor_mapper.reanchor(raw_pixel_pose)

        cursor_fps = self.cursor_meter.tick(timestamp) if cursor_position is not None else 0.0
        if not new_landmark:
            landmark_fps = self._latest_metrics.landmark_fps
        metrics = self._metrics(
            time.monotonic() if now is None else frame_started_at,
            timestamp,
            frame_started_at,
            camera_fps,
            cursor_fps or self._latest_metrics.cursor_fps,
            landmark_fps or self._latest_metrics.landmark_fps,
        )
        self.controller.state.tracking_state = session_update.state.value
        self.controller.state.session_id = session_update.session_id
        self.controller.state.flow_quality = flow_estimate.quality
        if cursor_position is not None:
            self.controller.state.cursor_x, self.controller.state.cursor_y = cursor_position
        self.diagnostics.record(
            timestamp=timestamp,
            state=session_update.state.value,
            session_id=session_update.session_id,
            landmark_timestamp=(packet.source_timestamp if packet is not None else None),
            flow_points=flow_estimate.tracked_points,
            flow_quality=flow_estimate.quality,
            flow_fb_error=flow_estimate.forward_backward_error,
            palm_x=(current_observation.x if current_observation is not None else None),
            palm_y=(current_observation.y if current_observation is not None else None),
            palm_scale=(current_observation.scale if current_observation is not None else None),
            cursor_position=cursor_position,
            commands=[command.type.value for command in commands],
            camera_fps=metrics.camera_fps,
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
