"""Receive the Android camera directly from its matching scrcpy server."""
from __future__ import annotations

import re
import secrets
import socket
import subprocess
import threading
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

from ..clock import monotonic
from ..performance import FrameRateMeter
from ..state import CameraStatus, StartupStage
from .models import CapturedFrame
from .phone_video import H264Decoder, H264PacketDecoder
from .android import ADB_STARTUP_TIMEOUT, find_scrcpy_executable, find_adb_executable, wait_for_device
from .phone_modes import PhoneMode, camera_capabilities, phone_modes, broken_green_frame
from .history import ModeRecord, phone_key
import time


NO_WINDOW = getattr(subprocess, 'CREATE_NO_WINDOW', 0)


def is_scrcpy_available():
    executable = find_scrcpy_executable()
    return bool(executable and (Path(executable).parent/'scrcpy-server').is_file() and find_adb_executable())


def list_adb_devices(adb=None):
    adb = adb or find_adb_executable()
    if not adb:
        return []
    try:
        output = subprocess.check_output([adb, 'devices'], text=True,
                                         timeout=ADB_STARTUP_TIMEOUT, creationflags=NO_WINDOW)
        return [parts[0] for line in output.splitlines() if len(parts := line.split()) == 2 and parts[1] == 'device']
    except (OSError, subprocess.SubprocessError):
        return []


def selected_camera(output, facing):
    """Read the first camera with the requested facing from scrcpy's listing."""
    groups, current = [], None
    for line in output.splitlines():
        camera = re.search(r'--camera-id=([^\s]+).*?\((front|back|external)\b', line)
        if camera:
            current = [camera.group(1), camera.group(2), set()]
            groups.append(current)
        elif current is not None and re.search(r'\bhigh[- ]speed\b', line, re.I):
            current = None
        elif current is not None:
            for width, height in re.findall(r'(?<!\d)(\d{2,5})\s*[x×]\s*(\d{2,5})(?!\d)', line):
                size = int(width), int(height)
                if all(16 <= n <= 16384 for n in size):
                    current[2].add(size)
    selected = next((group for group in groups if group[1] == facing), None)
    if selected is None:
        return None, ()
    camera_id, _, sizes = selected
    if not re.fullmatch(r'[A-Za-z0-9_./:\-]{1,80}', camera_id):
        return None, ()
    return camera_id, tuple(sorted(sizes, key=lambda s: (s[0]*s[1], s[0], s[1]), reverse=True))


def camera_sizes(output, facing):
    return selected_camera(output, facing)[1]


def quality_attempts(sizes):
    return tuple((size, fps) for size in (sizes or (None,)) for fps in (60, 30))


@dataclass
class _Attempt:
    port: int
    stop: threading.Event = field(default_factory=threading.Event)
    process: object = None
    stream: object = None
    reader: object = None
    logger: object = None
    error: str = ''
    logs: deque = field(default_factory=lambda: deque(maxlen=12))
    samples: deque = field(default_factory=lambda: deque(maxlen=120))
    green_frames: int = 0


class ScrcpyCameraService:
    def __init__(self, device_name='scrcpy (Android)', auto_launch=True, camera_facing='front', phone_fps=0,
                 resolution=None, zoom=1.0, history=None):
        if camera_facing not in ('front', 'back'):
            raise ValueError("camera_facing must be 'front' or 'back'")
        self.device_name, self.camera_facing = device_name, camera_facing
        self.auto_launch = auto_launch
        self.device_id = 'scrcpy:android:0'
        self.status = CameraStatus(device_name=device_name, device_id=self.device_id)
        self._sequence_lock = threading.Condition(threading.RLock())
        self._stop = threading.Event()
        self._cancel = None
        self._attempt = None
        self._sequence = 0
        self._latest_packet = None
        self._meter = FrameRateMeter()
        self._adb = self._serial = self._remote = self._version = None
        self._camera_id = None
        self._framed_stream = False
        self.phone_fps = phone_fps
        self.resolution, self.zoom = resolution, zoom
        self.actual_zoom = 1.0
        self.history = history
        self._caps = self._profile = None
        self._progress = lambda message: None

    @property
    def phone_info(self):
        return self.camera_facing, self._serial, self._caps

    def set_progress_callback(self, callback):
        self._progress = callback

    def set_cancel_event(self, event):
        self._cancel = event

    def _canceled(self):
        return self._stop.is_set() or self._cancel is not None and self._cancel.is_set()

    def _run(self, *arguments, timeout=3):
        return subprocess.check_output([self._adb, '-s', self._serial, *arguments],
            stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace',
            timeout=timeout, creationflags=NO_WINDOW)

    def _server_command(self, *options):
        return [self._adb, '-s', self._serial, 'shell', f'CLASSPATH={self._remote}',
                'app_process', '/', 'com.genymobile.scrcpy.Server', self._version, *options]

    def _list_sizes(self):
        try:
            output = subprocess.check_output(self._server_command('list_camera_sizes=true', 'cleanup=false'),
                stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace',
                timeout=4, creationflags=NO_WINDOW)
            self._caps = camera_capabilities(output, self.camera_facing)
            self._camera_id, sizes = selected_camera(output, self.camera_facing)
            return sizes
        except (OSError, subprocess.SubprocessError):
            return ()

    def _publish(self, attempt, decoded):
        with self._sequence_lock:
            if self._canceled() or attempt is not self._attempt or attempt.stop.is_set():
                return
            if not self.status.ready and broken_green_frame(decoded.image):
                attempt.green_frames += 1
                if attempt.green_frames >= 3:
                    attempt.error = 'Камера передаёт повреждённые зелёные кадры'
                    self._sequence_lock.notify_all()
                return
            attempt.green_frames = 0
            attempt.samples.append(monotonic())
            self._sequence += 1
            self._latest_packet = CapturedFrame(self._sequence, decoded.timestamp, decoded.image, decoded.source_size)
            self.status.width, self.status.height = decoded.source_size
            self.status.fps = self._meter.tick(monotonic())
            self.status.last_frame_sequence = self._sequence
            self.status.last_frame_at = decoded.timestamp
            self._sequence_lock.notify_all()

    def _software_mode(self):
        try:
            listing = subprocess.check_output(self._server_command('list_encoders=true', 'cleanup=false'),
                stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace',
                timeout=3, creationflags=NO_WINDOW)
            encoders = re.findall(r'--video-codec=h264\s+--video-encoder=([\w.\-]+)\s+\(sw\)', listing)
            if encoders:
                return PhoneMode((1280, 720), 30, 30, encoder=encoders[0])
        except (OSError, subprocess.SubprocessError):
            pass
        return None

    def _initial_data(self, attempt, deadline):
        while not self._canceled() and not attempt.stop.is_set() and monotonic() < deadline:
            if attempt.process.poll() is not None:
                break
            try:
                attempt.stream = socket.create_connection(('127.0.0.1', attempt.port), timeout=.25)
                while not self._canceled() and not attempt.stop.is_set() and monotonic() < deadline:
                    try:
                        chunk = attempt.stream.recv(1 << 16)
                        if chunk:
                            return chunk, monotonic()
                        break
                    except socket.timeout:
                        if attempt.process.poll() is not None:
                            break
            except OSError:
                pass
            if attempt.stream:
                attempt.stream.close()
                attempt.stream = None
            attempt.stop.wait(.05)
        raise RuntimeError('Камера телефона не начала передавать видео')

    def _read_stream(self, attempt, deadline):
        try:
            decoder = H264PacketDecoder() if self._framed_stream else H264Decoder()
            chunk, received_at = self._initial_data(attempt, deadline)
            while not self._canceled() and not attempt.stop.is_set() and not attempt.error:
                if chunk is not None:
                    for decoded in decoder.feed(chunk, received_at):
                        self._publish(attempt, decoded)
                    chunk = None
                try:
                    chunk = attempt.stream.recv(1 << 16)
                    received_at = monotonic()
                except socket.timeout:
                    if self.status.last_frame_at and monotonic()-self.status.last_frame_at > 1.5:
                        raise RuntimeError('Камера телефона перестала передавать видео')
                    continue
                if not chunk:
                    raise RuntimeError('Связь с камерой телефона потеряна')
        except Exception as error:
            attempt.error = str(error)
        finally:
            with self._sequence_lock:
                if attempt is self._attempt and not self._canceled() and not attempt.stop.is_set():
                    self.status.ready = False
                    self.status.stage = StartupStage.ERROR
                    self.status.error = attempt.error or 'Поток камеры телефона остановлен'
                self._sequence_lock.notify_all()

    @staticmethod
    def _read_logs(attempt):
        try:
            for line in attempt.process.stdout:
                attempt.logs.append(line.strip())
        except (OSError, ValueError):
            pass

    def _dispose_attempt(self):
        attempt, self._attempt = self._attempt, None
        if attempt is None:
            return
        attempt.stop.set()
        if attempt.stream is not None:
            try:
                attempt.stream.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            attempt.stream.close()
        if attempt.process is not None and attempt.process.poll() is None:
            try:
                # Let the remote encoder release its camera after socket EOF
                # before another resolution is tried on the same device.
                attempt.process.wait(timeout=.6)
            except (OSError, subprocess.SubprocessError):
                try:
                    attempt.process.terminate()
                    attempt.process.wait(timeout=.8)
                except (OSError, subprocess.SubprocessError):
                    try:
                        attempt.process.kill()
                        attempt.process.wait(timeout=.8)
                    except (OSError, subprocess.SubprocessError):
                        pass
        for thread in (attempt.reader, attempt.logger):
            if thread and thread is not threading.current_thread():
                thread.join(1)
        if attempt.process is not None and attempt.process.stdout is not None:
            attempt.process.stdout.close()
        try:
            self._run('forward', '--remove', f'tcp:{attempt.port}', timeout=1)
        except (OSError, subprocess.SubprocessError):
            pass

    def _start_mode(self, size, fps, timeout):
        self._dispose_attempt()
        self._sequence, self._latest_packet = 0, None
        self._meter.reset()
        self.status = CameraStatus(device_name=self.device_name, device_id=self.device_id)
        scid = f'{secrets.randbits(31):08x}'
        port = int(self._run('forward', 'tcp:0', f'localabstract:scrcpy_{scid}').strip())
        if not 0 < port <= 65535:
            raise RuntimeError('ADB не создал подключение камеры')
        attempt = self._attempt = _Attempt(port)
        selection = f'camera_id={self._camera_id}' if self._camera_id is not None else f'camera_facing={self.camera_facing}'
        options = ['video_source=camera', selection, f'camera_fps={fps}',
                   'video_codec=h264', 'video_bit_rate=20000000', 'audio=false', 'control=false',
                   'tunnel_forward=true', f'scid={scid}', 'raw_stream=true',
                   'downsize_on_error=false', 'cleanup=false', 'power_on=false']
        # 4.1 has a verified packet-header layout. Older/unknown servers retain
        # the original raw decoder. Ordering matters: raw_stream disables all
        # metadata first, then only per-frame headers are enabled again.
        self._framed_stream = self._version == '4.1'
        if self._framed_stream:
            options.append('send_frame_meta=true')
        if self.zoom != 1:
            options.append(f'camera_zoom={self.zoom:.4f}')
        if self._profile is not None:
            options.append(f'max_fps={self._profile.output_fps}')
            if self._profile.high_speed:
                options.append('camera_high_speed=true')
            if self._profile.encoder:
                options.append(f'video_encoder={self._profile.encoder}')
        if size is not None:
            options.append(f'camera_size={size[0]}x{size[1]}')
        attempt.process = subprocess.Popen(self._server_command(*options), stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace', creationflags=NO_WINDOW)
        deadline = monotonic()+timeout
        attempt.logger = threading.Thread(target=self._read_logs, args=(attempt,), name='phone-log', daemon=True)
        attempt.reader = threading.Thread(target=self._read_stream, args=(attempt, deadline), name='phone-video', daemon=True)
        attempt.logger.start()
        attempt.reader.start()
        with self._sequence_lock:
            def warmed():
                return (self._sequence >= 2 and (self._profile is None
                        or (len(attempt.samples) >= 12 and attempt.samples[-1]-attempt.samples[0] >= .55)))
            while not warmed() and not self._canceled() and not attempt.error:
                remaining = deadline-monotonic()
                if remaining <= 0:
                    break
                self._sequence_lock.wait(min(.05, remaining))
            if warmed() and not self._canceled() and not attempt.error:
                actual = sorted((self.status.width, self.status.height))
                if size is not None and any(abs(a-b) > 16 for a, b in zip(actual, sorted(size))):
                    return False
                if self._profile is not None and self._profile.output_fps == 60 and self.status.fps < 48:
                    attempt.error = 'Камера не выдаёт запрошенные 60 FPS'
                    return False
                self.status.ready = True
                self.status.stage = StartupStage.READY
                zooms = [float(match[1]) for line in tuple(attempt.logs)
                         if (match := re.search(r'Set camera zoom: ([0-9.]+)', line))]
                self.actual_zoom = zooms[-1] if zooms else 1.0
                if abs(self.actual_zoom-self.zoom) > .01:
                    self.status.warning = f'Камера применила масштаб {self.actual_zoom:g}× вместо {self.zoom:g}×'
                return True
        return False

    def open(self):
        self.close()
        self._stop.clear()
        self._camera_id = None
        self._caps = self._profile = None
        error = 'Камера телефона не запустилась'
        try:
            if self._canceled():
                raise RuntimeError('Подключение телефона отменено')
            self._prepare_device()
            sizes = self._list_sizes()
            attempts = (phone_modes(self._caps, self.phone_fps, self.resolution) if self._caps is not None else
                        tuple(PhoneMode(size, fps, fps) for size, fps in quality_attempts((self.resolution,) if self.resolution else sizes)
                              if self.phone_fps != 30 or fps == 30))
            if self.history and not self.resolution:
                attempts = self.history.ordered(phone_key(self._serial, self.camera_facing), attempts, self.phone_fps)
            deadline = monotonic()+25
            for profile in attempts:
                if self._canceled() or monotonic() >= deadline:
                    break
                self._profile = profile
                self._progress(f'Проверяем камеру телефона · {profile.output_fps} FPS')
                started = self._start_mode(profile.size, profile.capture_fps, min(3.5, deadline-monotonic()))
                self._record_mode(profile, started)
                if started:
                    if self.phone_fps == 60 and profile.output_fps != 60:
                        self.status.warning = '; '.join(filter(None, (self.status.warning,
                            'Запрошено 60 FPS, камера передаёт 30 FPS в доступных режимах')))
                    return self.status
            if not self._canceled() and monotonic() < deadline:
                profile = self._software_mode()
                if profile is not None and self.resolution:
                    from dataclasses import replace
                    profile = replace(profile, size=self.resolution)
                if profile is not None and monotonic() < deadline:
                    self._profile = profile
                    if self._start_mode(profile.size, profile.capture_fps, min(3.5, deadline-monotonic())):
                        self._record_mode(profile, True)
                        self.status.warning = '; '.join(filter(None, (self.status.warning, 'Режим совместимости камеры · 30 FPS')))
                        return self.status
            error = 'Не удалось получить видео выбранной камеры. Проверьте доступ к камере и Android 12 или новее'
            if self.resolution:
                error = f'Разрешение {self.resolution[0]}×{self.resolution[1]} не запустилось. Выберите «Авто» или другой размер'
        except (OSError, subprocess.SubprocessError, ValueError, RuntimeError) as failure:
            error = str(failure)
        self.close()
        self.status = CameraStatus(stage=StartupStage.ERROR, error=error,
                                   device_name=self.device_name, device_id=self.device_id)
        return self.status

    def _record_mode(self, profile, success):
        if self.history is None or self._canceled() or profile.size is None:
            return
        error = self._attempt.error if self._attempt is not None else ''
        self.history.remember(phone_key(self._serial, self.camera_facing), ModeRecord(
            *profile.size, profile.output_fps, round(self.status.fps, 2), success,
            error or ('' if success else 'Режим не запустился'), profile.capture_fps,
            profile.high_speed, profile.encoder or '', time.time()))

    def _prepare_device(self):
        if self._canceled():
            raise RuntimeError('Подключение телефона отменено')
        executable = find_scrcpy_executable() if self.auto_launch else None
        self._adb = find_adb_executable()
        server = Path(executable).parent/'scrcpy-server' if executable else None
        if not server or not server.is_file() or not self._adb:
            raise RuntimeError('Нужна полная папка scrcpy с adb.exe и scrcpy-server')
        output = subprocess.check_output([executable, '--version'], text=True, timeout=3, creationflags=NO_WINDOW)
        match = re.search(r'^scrcpy ([0-9][0-9A-Za-z._+\-]{0,50})(?:\s|$)', output, re.M)
        if not match:
            raise RuntimeError('Не удалось определить версию scrcpy')
        self._version = match.group(1)
        numbers = re.match(r'(\d+)\.(\d+)', self._version)
        if numbers is None or tuple(map(int, numbers.groups())) < (2, 2):
            raise RuntimeError('Для камеры телефона нужен scrcpy 2.2 или новее')
        if self._canceled():
            raise RuntimeError('Подключение телефона отменено')
        devices = list_adb_devices(self._adb)
        if len(devices) > 1:
            raise RuntimeError('Подключено несколько устройств ADB. Оставьте нужный телефон')
        self._serial = devices[0] if devices else wait_for_device(self._adb, self._canceled, self._stop.wait, self._progress)
        self._remote = f'/data/local/tmp/rehand-camera-{secrets.token_hex(8)}.jar'
        if self._canceled():
            raise RuntimeError('Подключение телефона отменено')
        self._run('push', str(server), self._remote, timeout=4)
        if self._canceled():
            raise RuntimeError('Подключение телефона отменено')

    def read_latest(self, last_camera_sequence=-1, timeout=.08):
        with self._sequence_lock:
            if self.status.error:
                raise RuntimeError(self.status.error)
            if self._canceled():
                return None
            if self._latest_packet is not None and self._latest_packet.sequence > last_camera_sequence:
                return self._latest_packet
            if timeout > 0:
                self._sequence_lock.wait(timeout)
                if self.status.error:
                    raise RuntimeError(self.status.error)
                if not self._canceled() and self._latest_packet is not None and self._latest_packet.sequence > last_camera_sequence:
                    return self._latest_packet
        return None

    def read(self):
        with self._sequence_lock:
            return (True, self._latest_packet.image) if self._latest_packet else (False, None)

    def close(self):
        self._stop.set()
        with self._sequence_lock:
            self._sequence_lock.notify_all()
        self._dispose_attempt()
        if self._remote and self._adb and self._serial:
            try:
                self._run('shell', 'rm', '-f', self._remote, timeout=1)
            except (OSError, subprocess.SubprocessError):
                pass
        self._remote = None
        with self._sequence_lock:
            self._latest_packet = None
            self._sequence = 0
            self.status = CameraStatus(device_name=self.device_name, device_id=self.device_id)


def query_phone_capabilities(facing, cancel):
    """List metadata with an owned temporary server, without opening a camera."""
    service = ScrcpyCameraService(camera_facing=facing)
    service.set_cancel_event(cancel)
    try:
        service._prepare_device()
        service._list_sizes()
        if service._canceled():
            raise RuntimeError('Обновление отменено')
        if service._caps is None:
            raise RuntimeError('Телефон не сообщил размеры камеры. Можно использовать «Авто»')
        return service._serial, service._caps
    finally:
        service.close()
