import io
import socket
import subprocess
import threading
from unittest.mock import MagicMock

import numpy as np
import pytest

from rehand.camera.phone_video import DecodedVideo
from rehand.camera.scrcpy import ScrcpyCameraService, _Attempt, camera_sizes, quality_attempts
from rehand.clock import monotonic
from .test_phone_video import encoded_video, framed_video


LISTING = '''[server] INFO: List of cameras:
    --camera-id=0    (back, 8000x6000, fps={30, 60})
        - 1920x1080
        - 3840x2160
      High speed capture (--camera-high-speed):
        - 1280x720 (fps={120, 240})
    --camera-id=1    (front, 4000x3000, fps={15, 30, 60})
        - 640x480
        - 1920x1080
        - 3840x2160
        - 1920x1080
      High speed capture (--camera-high-speed):
        - 4096x2160 (fps={120})
    --camera-id=2    (front, 8000x6000, fps={30})
        - 8000x6000
'''


def test_sizes_follow_selected_camera_and_exclude_sensor_and_high_speed_modes():
    assert camera_sizes(LISTING, 'front') == ((3840, 2160), (1920, 1080), (640, 480))
    assert camera_sizes(LISTING, 'back') == ((3840, 2160), (1920, 1080))
    assert camera_sizes(LISTING, 'external') == ()
    assert camera_sizes('malformed output', 'front') == ()


def test_resolution_has_priority_over_fps_and_default_has_no_640_limit():
    assert quality_attempts(((3840, 2160), (1920, 1080))) == (
        ((3840, 2160), 60), ((3840, 2160), 30), ((1920, 1080), 60), ((1920, 1080), 30))
    assert quality_attempts(()) == ((None, 60), (None, 30))


def configured(monkeypatch, tmp_path):
    executable = tmp_path/'scrcpy.exe'
    executable.write_bytes(b'test')
    (tmp_path/'scrcpy-server').write_bytes(b'test server')
    monkeypatch.setattr('rehand.camera.scrcpy.find_scrcpy_executable', lambda: str(executable))
    monkeypatch.setattr('rehand.camera.scrcpy.find_adb_executable', lambda: 'test-adb')
    monkeypatch.setattr('rehand.camera.scrcpy.list_adb_devices', lambda adb: ['test-phone'])
    monkeypatch.setattr('rehand.camera.scrcpy.subprocess.check_output', lambda *a, **k: 'scrcpy 4.1\n')
    service = ScrcpyCameraService()
    calls = []
    monkeypatch.setattr(service, '_run', lambda *a, **k: calls.append(a) or '')
    monkeypatch.setattr(service, '_list_sizes', lambda: ((3840, 2160), (1920, 1080)))
    return service, calls


def test_open_accepts_maximum_at_30_before_trying_smaller_at_60(monkeypatch, tmp_path):
    service, calls = configured(monkeypatch, tmp_path)
    tried = []
    def mode(size, fps, timeout):
        tried.append((size, fps))
        service.status.ready = fps == 30
        return service.status.ready
    monkeypatch.setattr(service, '_start_mode', mode)
    try:
        assert service.open().ready
        assert tried == [((3840, 2160), 60), ((3840, 2160), 30)]
        assert service._version == '4.1'
        assert calls[0][0] == 'push'
    finally:
        service.close()
    assert calls[-1][:3] == ('shell', 'rm', '-f')
    assert calls[-1][-1].startswith('/data/local/tmp/rehand-camera-')


def test_open_falls_back_only_after_both_large_modes_fail(monkeypatch, tmp_path):
    service, _ = configured(monkeypatch, tmp_path)
    tried = []
    def mode(size, fps, timeout):
        tried.append((size, fps))
        return size == (1920, 1080)
    monkeypatch.setattr(service, '_start_mode', mode)
    try:
        service.open()
        assert tried == [((3840, 2160), 60), ((3840, 2160), 30), ((1920, 1080), 60)]
    finally:
        service.close()


@pytest.mark.parametrize('devices', [[], ['one', 'two']])
def test_open_requires_one_authorized_device(monkeypatch, tmp_path, devices):
    service, calls = configured(monkeypatch, tmp_path)
    monkeypatch.setattr('rehand.camera.scrcpy.list_adb_devices', lambda adb: devices)
    def no_authorization(*args):
        raise RuntimeError('Не получено разрешение телефона')
    monkeypatch.setattr('rehand.camera.scrcpy.wait_for_device', no_authorization)
    assert not service.open().ready
    assert service.status.error and calls == []


def test_canceled_open_does_not_launch_any_program(monkeypatch):
    service = ScrcpyCameraService()
    stop = threading.Event()
    stop.set()
    service.set_cancel_event(stop)
    start = MagicMock(side_effect=AssertionError('program must not start'))
    monkeypatch.setattr('rehand.camera.scrcpy.find_scrcpy_executable', start)
    assert not service.open().ready
    assert not start.called


def test_cancellation_during_version_check_skips_device_queries(monkeypatch, tmp_path):
    service, calls = configured(monkeypatch, tmp_path)
    canceled = threading.Event()
    service.set_cancel_event(canceled)
    def version(*args, **kwargs):
        canceled.set()
        return 'scrcpy 4.1\n'
    monkeypatch.setattr('rehand.camera.scrcpy.subprocess.check_output', version)
    devices = MagicMock(return_value=['test-phone'])
    monkeypatch.setattr('rehand.camera.scrcpy.list_adb_devices', devices)
    assert not service.open().ready
    assert not devices.called and calls == []


@pytest.mark.parametrize('version', ['scrcpy 2.1\n', 'not scrcpy'])
def test_old_or_unrecognized_client_does_not_start_camera(monkeypatch, tmp_path, version):
    service, calls = configured(monkeypatch, tmp_path)
    monkeypatch.setattr('rehand.camera.scrcpy.subprocess.check_output', lambda *a, **k: version)
    assert not service.open().ready
    assert service.status.error and calls == []


def test_latest_frame_keeps_source_time_size_and_does_not_repeat(monkeypatch):
    service = ScrcpyCameraService()
    attempt = service._attempt = _Attempt(1234)
    monkeypatch.setattr(service, '_run', lambda *a, **k: '')
    try:
        for index in range(5):
            image = np.full((720, 1280, 3), index, np.uint8)
            service._publish(attempt, DecodedVideo(image, 10+index/30, (3840, 2160)))
        packet = service.read_latest(0, 0)
        assert packet.sequence == 5 and packet.source_size == (3840, 2160)
        assert packet.timestamp == 10+4/30
        assert packet.image.shape == (720, 1280, 3)
        assert service.status.width == 3840 and service.status.height == 2160
        assert service.read_latest(5, 0) is None
        service._publish(_Attempt(9999), DecodedVideo(image, 20, (1, 1)))
        assert service.read_latest(0, 0).sequence == 5
    finally:
        service.close()


@pytest.mark.parametrize('framed',[False,True])
def test_socket_timeout_never_redecodes_the_previous_chunk(monkeypatch,framed):
    service = ScrcpyCameraService()
    service._framed_stream = framed
    attempt = service._attempt = _Attempt(1234)
    attempt.stream = MagicMock()
    attempt.stream.recv.side_effect = [socket.timeout(), socket.timeout(), b'']
    decoder = MagicMock()
    decoder.feed.return_value = []
    monkeypatch.setattr('rehand.camera.scrcpy.H264PacketDecoder' if framed else 'rehand.camera.scrcpy.H264Decoder', lambda: decoder)
    monkeypatch.setattr(service, '_initial_data', lambda *a: (b'first chunk', 10))
    monkeypatch.setattr(service, '_run', lambda *a, **k: '')
    service._read_stream(attempt, 100)
    assert decoder.feed.call_args_list == [((b'first chunk', 10),)]
    assert not service.status.ready and service.status.error
    with pytest.raises(RuntimeError, match='потеряна'):
        service.read_latest(0, 0)
    service.close()


def test_close_only_removes_its_own_forward_process_and_server(monkeypatch):
    service = ScrcpyCameraService()
    service._adb, service._serial = 'adb', 'test-phone'
    service._remote = '/data/local/tmp/rehand-camera-owned.jar'
    attempt = service._attempt = _Attempt(32123)
    attempt.process = MagicMock(stdout=io.StringIO())
    attempt.process.poll.return_value = None
    attempt.process.wait.side_effect = [subprocess.TimeoutExpired('owned-adb', .6), 0]
    attempt.stream = MagicMock()
    calls = []
    monkeypatch.setattr(service, '_run', lambda *a, **k: calls.append(a) or '')
    service.close()
    assert attempt.stop.is_set() and attempt.process.terminate.called
    assert calls == [('forward', '--remove', 'tcp:32123'),
                     ('shell', 'rm', '-f', '/data/local/tmp/rehand-camera-owned.jar')]
    assert service._attempt is None and service._latest_packet is None
    service.close()
    assert len(calls) == 2


@pytest.mark.parametrize('requested, ready', [((1920, 1080), True), ((3840, 2160), False)])
@pytest.mark.parametrize('zoom', [1.0, 1.5, .5])
@pytest.mark.parametrize('version',['3.3','4.1'])
def test_real_h264_socket_source_uses_native_frames_and_owned_lifecycle(monkeypatch, requested, ready, zoom,version):
    data = (framed_video if version=='4.1' else encoded_video)(1920,1080,count=6)
    listener = socket.socket()
    listener.bind(('127.0.0.1', 0))
    listener.listen()
    listener.settimeout(3)
    port = listener.getsockname()[1]
    finished, stop = threading.Event(), threading.Event()
    def produce():
        try:
            stream, _ = listener.accept()
            with stream:
                for start in range(0, len(data), 512):
                    if stop.is_set():
                        break
                    stream.sendall(data[start:start+512])
                    stop.wait(.002)
                stream.settimeout(3)
                stream.recv(1)  # Closing the input source closes this connection.
        except OSError:
            pass
        finally:
            finished.set()
    producer = threading.Thread(target=produce, daemon=True)
    class Process:
        stdout = io.StringIO(f'Set camera zoom: {max(1, zoom)}\n' if zoom != 1 else '')
        def poll(self): return 0 if finished.is_set() else None
        def wait(self, timeout):
            if not finished.wait(timeout):
                raise subprocess.TimeoutExpired('test-server', timeout)
            return 0
        def terminate(self): stop.set()
        kill = terminate
    commands = []
    def launch(command, **kwargs):
        commands.append(command)
        producer.start()
        return Process()
    monkeypatch.setattr('rehand.camera.scrcpy.subprocess.Popen', launch)
    service = ScrcpyCameraService(zoom=zoom)
    service._adb, service._serial, service._version = 'adb', 'test-phone', version
    service._remote, service._camera_id = '/data/local/tmp/rehand-camera-test.jar', '1'
    calls = []
    monkeypatch.setattr(service, '_run', lambda *a, **k: calls.append(a) or str(port))
    try:
        assert service._start_mode(requested, 30, 2) is ready
        packet = service.read_latest(0, 0)
        assert packet.source_size == (1920, 1080)
        assert packet.image.shape == (720, 1280, 3)
        assert 0 <= monotonic()-packet.timestamp < .5
        command = commands[0]
        assert (f'camera_zoom={zoom:.4f}' in command) == (zoom != 1)
        if ready:
            assert service.actual_zoom == max(1, zoom)
            assert bool(service.status.warning) == (zoom < 1)
        for option in ('raw_stream=true', 'camera_id=1', 'camera_fps=30', 'audio=false', 'control=false', 'downsize_on_error=false'):
            assert option in command
        assert ('send_frame_meta=true' in command)==(version=='4.1')
        if version=='4.1':
            assert command.index('raw_stream=true') < command.index('send_frame_meta=true')
        assert not any('camera_facing=' in value or '--record' in value for value in command)
        canceled = threading.Event()
        service.set_cancel_event(canceled)
        canceled.set()
        assert service.read_latest(0, 0) is None
    finally:
        service.close()
        listener.close()
        producer.join(3)
    assert not producer.is_alive()
    assert ('forward', '--remove', f'tcp:{port}') in calls
