from __future__ import annotations

import threading
import math
import time
from .clock import monotonic
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

from .hand.cursor import AbsolutePalmMapper, ScreenRect
from .hand.landmarker import AsyncHandLandmarker
from .hand.runtime import HandInputRuntime
from .windows_timing import InputTiming
from .camera.framing import crop_frame
from .hand.simple_pipeline import SimpleHandPipeline
from .presentation import ActionLabel, Snapshot, recognition_hint
from .hand.pinch_model import ProfileStore
from .hand.pinch_calibration import CalibrationStatus, PinchCalibration
from .settings import SettingsStore
from .sources import SourceManager
from .camera_catalog import CameraCatalog
from .camera.history import ModeHistory
from .virtual_mouse import VirtualMouse


class ApplicationService:
    """Own lifecycle and input; the GUI only reads immutable snapshots."""

    def __init__(self, screen: ScreenRect, mouse, *, store=None, sources=None,
                 model_factory=AsyncHandLandmarker, clock=monotonic, experimental_pinch=False,
                 visible_contact=False):
        self.screen, self.mouse, self.clock = screen, mouse, clock
        self.store = store or SettingsStore()
        self.settings = self.store.load()
        self.visible_contact = bool(visible_contact)
        self.experimental_pinch = bool(experimental_pinch) and not self.visible_contact
        self.pinch_profiles = ProfileStore(self.store.path.with_name('pinch_profiles.json'))
        self._source_identity = ''
        self.calibration = None
        self._calibration_identity = ''
        self._brightness = None
        self._quality_at = float('-inf')
        self.sources = sources or SourceManager(ModeHistory(self.store.path.with_name('camera_modes.json')))
        self.catalog = CameraCatalog(self.sources)
        self.model_factory = model_factory
        self.lock = threading.RLock()
        self.snapshot = Snapshot(visible_contact=self.visible_contact)
        self.pipeline = self.runtime = None
        self.virtual = None
        self.generation = 0
        self.closed = False
        self._configuration_depth = 0
        self._stop = threading.Event()
        self._model_ready = threading.Event()
        self._source_stop = threading.Event()
        self._source_thread = None
        self._model_thread = self._watchdog_thread = None
        self._source_ready = False
        self._frame = None
        self._full_frame = None
        self._frame_at = None
        self._connected_at = None
        self._frame_sequence = 0
        self._source_name = ''
        self._source_size = None
        self._phone_fps = None
        self._error = ''
        self._notice = ''
        self._stage = 'Запуск'
        self._action = ActionLabel()
        self._last_source_settings = None
        self._settings_writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix='settings')
        self._input_timing = InputTiming(prioritize=True)

    def start(self):
        with self.lock:
            if self.closed or self._model_thread is not None:
                return
            self._model_thread = threading.Thread(target=self._initialize_model, name='hand-model', daemon=True)
            self._model_thread.start()
            self._watchdog_thread = threading.Thread(target=self._watchdog, name='hand-watchdog', daemon=True)
            self._watchdog_thread.start()
        self.connect_source()

    def _initialize_model(self):
        try:
            model = self.model_factory()
            with self.lock:
                canceled = self.closed
                if not canceled:
                    configure = getattr(model,'configure_addons',None)
                    if configure is not None:
                        configure(self.settings.hand_refiner,self.settings.finger_flow)
                    mapper = AbsolutePalmMapper(self.screen, self.settings.inverse_x,
                                                control_area=self.settings.active_control_area)
                    self.pipeline = SimpleHandPipeline(model, mapper, clock=self.clock,
                                                       visible_contact=self.visible_contact)
                    self.pipeline.controller.state.enabled = False
                    self.pipeline.controller.scroll_speed = self.settings.scroll_speed
                    self.pipeline.pinch_pointer.pinch_slowdown = self.settings.pinch_slowdown
                    self.pipeline.drag_release = self.settings.drag_release
                    self.pipeline.pinch_model = self._profile_for_source()
                    self.pipeline.reset(self.mouse.position(), now=self.clock())
                    self.runtime = HandInputRuntime(self.pipeline, self.mouse, clock=self.clock)
                    if self._configuration_depth:
                        self.runtime.set_inhibited(True)
                    self._model_ready.set()
                    self._publish_locked()
            if canceled:
                # Initialization can finish after the window closes. Keep its
                # worker alive until the unowned inference model is disposed.
                model.close()
                wait = getattr(model, 'wait_closed', None)
                if wait is not None:
                    wait()
        except Exception as error:
            with self.lock:
                if not self.closed:
                    self._error = f'Распознавание не запустилось: {error}'
                    self._publish_locked()

    def _publish_locked(self):
        now = self.clock()
        pipeline, runtime = self.pipeline, self.runtime
        ready = self._source_ready and pipeline is not None and not self._error
        stage = 'Распознавание' if self._source_ready and pipeline is None and not self._error else self._stage
        values = dict(generation=self.generation, stage=stage, ready=ready, error=self._error,
                      notice=self._notice, source_name=self._source_name,
                      frame=self._frame, full_frame=self._full_frame,
                      frame_sequence=self._frame_sequence, frame_timestamp=self._frame_at,
                      testing=self.virtual is not None, source_size=self._source_size,
                      visible_contact=self.visible_contact)
        values.update(hand_refiner=self.settings.hand_refiner,finger_flow=self.settings.finger_flow)
        if self.settings.hand_refiner:
            values['addon_status'] = 'RTMPose: ожидание распознавания'
        elif self.settings.finger_flow:
            values['addon_status'] = 'Сопровождение пальцев включено'
        values['cursor'] = self.cursor_position()
        if pipeline is not None:
            with pipeline.lock:
                state = pipeline.controller.state
                addons = getattr(pipeline.landmarker,'addons',None)
                if addons is not None:
                    status = addons.status()
                    values['addon_error'] = bool(status['error'])
                    values.update(addon_status=status['error'] or ('RTMPose: загрузка / ожидание руки' if status['loading'] else
                        f'RTMPose: {status["milliseconds"]:.0f} мс' if status['rtmpose'] else
                        'Сопровождение пальцев включено' if status['flow'] else 'Надстройки выключены'))
                finger = pipeline.finger_input
                values.update(finger_source=finger.source,finger_predicted=finger.predicted,
                    finger_status=finger.reason if finger.external else '',
                    finger_age_ms=finger.age_ms if finger.external else None)
                if pipeline.finger_display is not None and self._source_ready and pipeline.last_observation_at is not None:
                    fresh = 0 <= now-pipeline.last_observation_at <= .09
                    if finger.external: fresh = fresh and 0 <= now-finger.at <= .09
                    if fresh:
                        values['finger_landmarks'] = tuple((p.x,p.y) for p in pipeline.finger_display.landmark)
                age = now - pipeline.last_observation_at if pipeline.last_observation_at is not None else None
                landmarks = pipeline.visual_landmarks(now) if self._source_ready else None
                values.update(enabled=ready and state.enabled and not self._configuration_depth, tracking=state.tracking_state,
                              landmarks=tuple((p.x, p.y) for p in landmarks.landmark) if landmarks else (),
                              observation_age_ms=max(0, age * 1000) if age is not None and self._source_ready else None,
                              camera_fps=(self._phone_fps if self._phone_fps is not None else pipeline._camera_fps)
                                         if self._source_ready else 0,
                              model_fps=pipeline.recognition_fps(now) if self._source_ready else 0,
                              pressed=runtime.mouse.left_pressed if runtime else False,
                              scroll_reason=getattr(pipeline, 'scroll_reason', ''),
                              input_error=runtime.error if runtime else '')
                phase = pipeline.controller.pinch_state.value
                rearm = getattr(pipeline.controller, 'pinch_rearm_required', False)
                values.update(pinch_observed=pipeline.pinch_measured,
                    pinch_available=pipeline.pinch_available,pinch_phase=phase,
                    pinch_rearm_required=rearm,
                    pinch_profile=pipeline.pinch_model is not None,
                    pinch_probability=pipeline.pinch_probability,hand_size_pixels=pipeline.hand_size_pixels,
                    recognition_hint=recognition_hint(state.tracking_state,values['observation_age_ms'],
                        pipeline.pinch_available,pipeline.hand_size_pixels,self._brightness,phase,
                        rearm_required=rearm))
                action = state.current_gesture if state.enabled and not self._configuration_depth else ''
                immediate = state.mouse_pressed or state.current_gesture in ('Щипок','Отпущено', 'Управление на паузе')
                values['action'] = self._action.update(action, now, immediate=immediate)
        if runtime:
            values.update(last_action=runtime.last_action, last_action_at=runtime.last_action_at,
                          scroll_steps=runtime.scroll_steps)
        self.snapshot = Snapshot(**values)
        self._input_timing.set_active(self.snapshot.enabled and not self.closed)

    def latest(self):
        # Publication replaces one immutable snapshot. GUI reads must never
        # wait for a worker holding the lifecycle or pipeline lock.
        return self.snapshot

    def begin_pinch_setup(self):
        with self.lock:
            if not self.experimental_pinch or self.closed or not self.snapshot.ready or self.virtual or self.calibration or not self._source_identity:
                return False
            self.begin_configuration()
            self._calibration_identity = self._source_identity
            self.calibration = PinchCalibration(self.clock,
                diagnostic_path=self.store.path.with_name('pinch_calibration_last.json'),camera_id=self._source_identity)
            with self.pipeline.lock:
                self.pipeline.pinch_calibration = self.calibration
            return True

    def _profile_for_source(self):
        return self.pinch_profiles.models.get(self._source_identity) if self.experimental_pinch and not self.settings.hand_refiner else None

    def capture_pinch_example(self):
        with self.lock:
            return self.calibration.capture() if self.calibration is not None else False

    def pinch_setup_status(self):
        with self.lock:
            if self.calibration is None or self.calibration.canceled:
                return CalibrationStatus(message=self._error or 'Настройка остановлена. Подключите камеру заново.')
            return self.calibration.status(self._settings_writer)

    def end_pinch_setup(self, *, apply=False):
        with self.lock:
            if self.calibration is None:
                return False
            session = self.calibration
            result = session.result
            session.save_report(self._settings_writer)
            accepted = (apply and not session.canceled and not self.closed and self._source_ready
                        and self._source_identity==self._calibration_identity
                        and result is not None and result.model is not None)
            if accepted:
                self.pinch_profiles.models[self._source_identity] = result.model
                self._settings_writer.submit(self.pinch_profiles.save).add_done_callback(self._saved)
            with self.pipeline.lock:
                self.pipeline.pinch_calibration = None
                self.pipeline.pinch_model = self._profile_for_source()
            session.cancel()
            self.calibration = None
            self.end_configuration()
            return bool(accepted)

    def reset_pinch_profile(self):
        with self.lock:
            self._pause_locked()
            self.pinch_profiles.models.pop(self._source_identity,None)
            if self.pipeline:
                with self.pipeline.lock:
                    self.pipeline.pinch_model = None
            self._settings_writer.submit(self.pinch_profiles.save).add_done_callback(self._saved)
            self._publish_locked()

    @property
    def connected_settings(self):
        return self._last_source_settings

    @property
    def can_restore_source(self):
        return self._last_source_settings is not None

    @property
    def connecting(self):
        return bool(self._source_thread and self._source_thread.is_alive() and not self._source_ready and not self._error)

    def apply_camera(self, changes, *, probe=False):
        self.set_settings(**changes)
        self.connect_source(probe=probe)

    def cursor_position(self):
        # Pointer feedback remains live even if no camera/model snapshot arrives.
        mouse = self.virtual or self.mouse
        try:
            return mouse.position()
        except Exception:
            return None

    def _pause_locked(self):
        if self.runtime:
            self.runtime.suspend()
            self.pipeline.controller.state.enabled = False
            # Keep inference alive while only OS actions are paused.
            self.runtime.resume()
        self._action = ActionLabel()

    def pause(self):
        with self.lock:
            self._pause_locked()
            self._publish_locked()

    def toggle(self):
        with self.lock:
            if self.closed or self._configuration_depth or not self.snapshot.ready or not self.runtime:
                return
            enabled = not self.pipeline.controller.state.enabled
            self._pause_locked()
            if self.runtime.error:
                self._publish_locked()
                return
            self.pipeline.controller.state.enabled = enabled
            self._publish_locked()

    def begin_configuration(self):
        with self.lock:
            self._configuration_depth += 1
            self._pause_locked()
            if self.runtime:
                self.runtime.set_inhibited(True)
            self._publish_locked()

    def end_configuration(self):
        with self.lock:
            if not self._configuration_depth:
                return
            self._configuration_depth -= 1
            if self.closed:
                return
            self._pause_locked()
            if self.runtime:
                self.runtime.set_inhibited(bool(self._configuration_depth))
            self._publish_locked()

    def set_settings(self, **changes):
        with self.lock:
            if self.closed:
                return
            values = {**vars(self.settings), **changes}
            settings = type(self.settings).from_dict(values)
            addons_changed = (settings.hand_refiner,settings.finger_flow) != (self.settings.hand_refiner,self.settings.finger_flow)
            if addons_changed:
                self._pause_locked()
                if self.pipeline:
                    configure = getattr(self.pipeline.landmarker,'configure_addons',None)
                    if configure is not None:
                        configure(settings.hand_refiner,settings.finger_flow)
            if self.runtime and (settings.inverse_x != self.settings.inverse_x
                                 or settings.control_area != self.settings.control_area
                                 or settings.active_control_area != self.settings.active_control_area
                                 or settings.phone_front_region != self.settings.phone_front_region
                                 or settings.phone_back_region != self.settings.phone_back_region):
                self._pause_locked()
                self.pipeline.reset(self.mouse.position(), now=self.clock())
            self.settings = settings
            if self.pipeline:
                with self.pipeline.lock:
                    self.pipeline.cursor_mapper.inverse_x = settings.inverse_x
                    self.pipeline.cursor_mapper.control_area = settings.active_control_area
                    self.pipeline.controller.scroll_speed = settings.scroll_speed
                    self.pipeline.pinch_pointer.pinch_slowdown = settings.pinch_slowdown
                    self.pipeline.drag_release = settings.drag_release
            future = self._settings_writer.submit(self.store.save, settings)
            future.add_done_callback(self._saved)
            self._publish_locked()

    def _saved(self, future):
        if future.cancelled():
            return
        error = future.exception()
        if error:
            with self.lock:
                self._notice = f'Не удалось сохранить настройки: {error}'
                self._publish_locked()

    def connect_source(self, *, probe=False):
        with self.lock:
            if self.closed:
                return
            if self.pipeline is None and self._model_thread is not None and not self._model_thread.is_alive():
                self._model_thread = threading.Thread(target=self._initialize_model, name='hand-model', daemon=True)
                self._model_thread.start()
            self._pause_locked()
            if self.calibration is not None:
                self.calibration.cancel()
            self._source_identity = ''
            self._brightness = None
            if self.pipeline:
                with self.pipeline.lock:
                    self.pipeline.pinch_model = None
            if self.virtual:
                self._end_test_locked()
            self.generation += 1
            generation = self.generation
            self._source_stop.set()
            previous = self._source_thread
            self._source_stop = threading.Event()
            self._source_ready = False
            self._error = ''
            self._notice = ''
            self._stage = 'Подключение камеры' if self.settings.source == 'camera' else 'Подключение телефона'
            self._frame = self._frame_at = None
            self._full_frame = None
            self._frame_sequence = 0
            self._source_name = ''
            self._source_size = None
            self._phone_fps = None
            self._publish_locked()
            self._source_thread = threading.Thread(target=self._source_worker,
                args=(generation, self.settings, self._source_stop, previous, probe), name=f'source-{generation}', daemon=True)
            self._source_thread.start()

    def _current(self, generation, stop):
        return not self.closed and generation == self.generation and not stop.is_set()

    def _source_progress(self, generation, stop, message):
        with self.lock:
            if self._current(generation, stop):
                self._stage = message
                self._publish_locked()

    def _source_worker(self, generation, settings, stop, previous, probe):
        source = None
        try:
            if previous:
                while previous.is_alive() and not stop.wait(.05):
                    previous.join(.01)
            if not self._current(generation, stop):
                return
            if probe and settings.source == 'camera':
                from .config import CAMERA_CANDIDATE_MODES
                with self.lock:
                    self._stage = 'Проверка разрешений'
                    self._publish_locked()
                for resolution in CAMERA_CANDIDATE_MODES:
                    if not self._current(generation, stop):
                        return
                    for candidate in self.sources.candidates(replace(settings, resolution=resolution)):
                        try:
                            self.sources.record(candidate.open())
                        finally:
                            candidate.close()
            error = 'Не удалось подключить источник'
            for source in self.sources.candidates(settings):
                if not self._current(generation, stop):
                    return
                set_cancel = getattr(source, 'set_cancel_event', None)
                if set_cancel is not None:
                    set_cancel(stop)
                progress = getattr(source, 'set_progress_callback', None)
                if progress is not None:
                    progress(lambda message: self._source_progress(generation, stop, message))
                status = source.open()
                if status.ready:
                    break
                error = status.error or error
                record_failure = getattr(self.sources, 'record_failure', None)
                if record_failure is not None:
                    record_failure(source, settings, status)
                source.close()
            else:
                raise RuntimeError(error)
            with self.lock:
                if not self._current(generation, stop):
                    return
                self.sources.record(status)
                record_phone = getattr(self.sources, 'record_phone', None)
                if settings.source == 'scrcpy' and record_phone is not None:
                    record_phone(source)
                self._source_ready = True
                self._connected_at = self.clock()
                self._stage = 'Готово'
                self._source_name = status.device_name
                self._source_identity = (f'phone:{source._serial}:{settings.facing}'
                                         if settings.source=='scrcpy' and getattr(source,'_serial',None)
                                         else status.device_id if settings.source=='camera' else '')
                if self.pipeline:
                    with self.pipeline.lock:
                        self.pipeline.pinch_model = self._profile_for_source()
                self._notice = status.warning or ''
                if settings.source == 'camera' and not settings.camera_id:
                    self.set_settings(camera_id=status.device_id)
                    settings = replace(settings, camera_id=status.device_id)
                self._last_source_settings = settings
                self._publish_locked()
            sequence = -1
            while self._current(generation, stop):
                packet = source.read_latest(sequence, timeout=.04)
                if packet is None:
                    continue
                sequence = packet.sequence
                with self.lock:
                    if not self._current(generation, stop):
                        return
                    # A late packet cannot briefly redraw the previous source.
                    raw = packet.image.copy()
                    raw.flags.writeable = False
                    self._full_frame = raw
                    region = (self.settings.phone_front_region if settings.facing == 'front'
                              else self.settings.phone_back_region)
                    image = crop_frame(raw, region) if settings.source == 'scrcpy' else raw
                    if not image.flags.c_contiguous:
                        image = image.copy()
                    image.flags.writeable = False
                    self._frame, self._frame_at, self._frame_sequence = image, packet.timestamp, sequence
                    self._source_size = packet.source_size or (packet.width, packet.height)
                    self._phone_fps = source.status.fps if settings.source == 'scrcpy' else None
                    now = self.clock()
                    if self.pipeline and now-self._quality_at>=.5:
                        self._quality_at = now
                        hand = self.pipeline.visual_landmarks(now)
                        if hand is not None:
                            points = hand.landmark
                            h,w = image.shape[:2]
                            x1,x2 = max(0,int(min(p.x for p in points)*w)),min(w,int(max(p.x for p in points)*w)+1)
                            y1,y2 = max(0,int(min(p.y for p in points)*h)),min(h,int(max(p.y for p in points)*h)+1)
                            region = image[y1:y2:max(1,(y2-y1)//24),x1:x2:max(1,(x2-x1)//24)]
                            self._brightness = float(region.mean()) if region.size else None
                        else:
                            self._brightness = None
                    runtime = self.runtime
                    token = runtime.begin() if runtime else None
                if runtime and token is not None:
                    runtime.process_frame(image, packet.timestamp, token,
                                          working_max_width=1280 if settings.source == 'scrcpy' else None)
                with self.lock:
                    if self._current(generation, stop):
                        self._publish_locked()
        except Exception as error:
            with self.lock:
                if self._current(generation, stop):
                    self._source_failed_locked(str(error))
        finally:
            if source:
                source.close()

    def _source_failed_locked(self, message):
        self._pause_locked()
        if self.calibration is not None:
            self.calibration.cancel()
        self._source_ready = False
        self._source_stop.set()
        self._frame = self._frame_at = None
        self._full_frame = None
        self._source_size = None
        self._phone_fps = None
        self._error = message
        self._publish_locked()

    def _watchdog(self):
        while not self._stop.wait(.01):
            try:
                with self.lock:
                    if self.closed:
                        return
                    if self.runtime:
                        self.runtime.poll()
                    latest_at = self._frame_at if self._frame_at is not None else self._connected_at
                    if self._source_ready and latest_at is not None and self.clock() - latest_at > 1.5:
                        self._source_failed_locked('Камера перестала передавать видео')
                    self._publish_locked()
            except Exception as error:
                with self.lock:
                    if not self.closed:
                        self._source_failed_locked(f'Управление остановлено: {error}')

    def begin_test(self):
        with self.lock:
            if self._configuration_depth or not self.snapshot.ready or not self.runtime or self.virtual:
                return False
            self._pause_locked()
            self.virtual = VirtualMouse(self.screen)
            self.runtime.mouse = self.virtual
            self.runtime.resume()
            self.runtime.last_action = ''
            self.runtime.scroll_steps = 0
            self.pipeline.controller.state.enabled = True
            self._publish_locked()
            return True

    def _end_test_locked(self):
        self._pause_locked()
        self.virtual = None
        self.runtime.mouse = self.mouse
        self.runtime.resume()
        self.pipeline.controller.state.enabled = False

    def end_test(self):
        with self.lock:
            if self.virtual:
                self._end_test_locked()
                self._publish_locked()

    def restore_source(self):
        with self.lock:
            settings = self._last_source_settings
            if settings:
                self.set_settings(source=settings.source, camera_id=settings.camera_id,
                                  resolution=settings.resolution, facing=settings.facing,
                                  camera_mode=settings.camera_mode, phone_fps=settings.phone_fps,
                                  phone_resolution=settings.phone_resolution, phone_zoom=settings.phone_zoom,
                                  video_preset=settings.video_preset)
        self.connect_source()

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            if self.calibration is not None:
                self.calibration.cancel()
            self._input_timing.close()
            self.generation += 1
            self._stop.set()
            self._source_stop.set()
            self.catalog.close()
            if self.runtime:
                self.runtime.close()
            else:
                self.mouse.release_all()
            if self.pipeline:
                self.pipeline.close()
        self._settings_writer.shutdown(wait=False)
        for worker in (self._source_thread, self._model_thread, self._watchdog_thread):
            if worker and worker is not threading.current_thread():
                worker.join(.4)

    def wait_closed(self, timeout=5.0):
        """Finish deferred model cleanup before Python stops its executors."""
        deadline = monotonic() + timeout
        workers = (self._source_thread, self._model_thread, self._watchdog_thread)
        for worker in workers:
            if worker and worker is not threading.current_thread():
                worker.join(max(0, deadline - monotonic()))
        pipeline = self.pipeline
        model_closed = pipeline is None or pipeline.wait_closed(max(0, deadline - monotonic()))
        inventory_closed = self.catalog.wait_closed(max(0, deadline-monotonic()))
        return model_closed and inventory_closed and all(not worker or not worker.is_alive() for worker in workers)
