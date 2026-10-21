import ctypes
from dataclasses import replace

import cv2
import numpy as np
import pytest

from rehand.camera.capture import CameraService
from rehand.camera.lighting import LowLightBrightener
from rehand.camera.models import CameraCandidate, CameraDevice, CameraSource
from rehand.camera.priority import CameraPriorityLease, CameraProperty, GUID
from rehand.settings import Settings, SettingsStore
from rehand.sources import SourceManager


class Control:
    def __init__(self, value=1):
        self.value = value
        self.writes = []
        self.closed = 0
        self.reject_change = False
    def __call__(self, path):
        assert path == 'physical-camera'
        return self
    def __enter__(self): return self
    def __exit__(self, *_): self.closed += 1
    def read(self): return self.value
    def write(self, value):
        self.writes.append(value)
        if not self.reject_change:
            self.value = value


def test_native_camera_control_matches_windows_sdk_layout():
    assert ctypes.sizeof(GUID) == 16
    assert ctypes.sizeof(CameraProperty) == 40
    assert CameraProperty.value.offset == 24
    assert CameraProperty.flags.offset == 28


def test_priority_lease_restores_original_and_disposes_each_temporary_control():
    native = Control()
    lease = CameraPriorityLease('physical-camera', control_factory=native)
    assert native.value == 0 and native.closed == 1
    lease.close()
    lease.close()
    assert native.value == 1 and native.writes == [0, 1] and native.closed == 2


@pytest.mark.parametrize('original', [0, 1])
def test_priority_lease_does_not_overwrite_external_setting(original):
    native = Control(original)
    lease = CameraPriorityLease('physical-camera', control_factory=native)
    writes = native.writes.copy()
    native.value = 1
    lease.close()
    assert native.value == 1 and native.writes == writes


def test_priority_lease_rejects_unconfirmed_write_and_attempts_rollback():
    native = Control()
    native.reject_change = True
    with pytest.raises(OSError, match='not confirmed'):
        CameraPriorityLease('physical-camera', control_factory=native)
    assert native.writes == [0, 1] and native.closed == 1


def test_priority_lease_recovers_when_verification_raises():
    native = Control()
    read = native.read
    def error_after_write():
        if native.writes == [0]:
            raise OSError('read failed')
        return read()
    native.read = error_after_write
    with pytest.raises(OSError, match='read failed'):
        CameraPriorityLease('physical-camera', control_factory=native)
    assert native.value == 1 and native.writes == [0, 1]


def test_brightener_preserves_full_geometry_channels_and_source_buffer():
    image = np.full((72,128,3), 20, np.uint8)
    image[10,40] = (0,80,255)
    original = image.copy()
    brightener = LowLightBrightener()
    corrected = brightener.apply(image,1)
    assert corrected.shape == image.shape and corrected.dtype == image.dtype
    assert np.array_equal(image,original)
    assert corrected.mean() > image.mean()
    assert tuple(corrected[10,40][[0,2]]) == (0,255)
    assert 1 < brightener.gamma <= 2.2


def test_brightener_leaves_well_lit_images_unchanged_and_adapts_gradually():
    bright = np.full((36,64,3),150,np.uint8)
    dark = np.full_like(bright,15)
    correction = LowLightBrightener()
    assert correction.apply(bright,0) is bright
    correction.apply(dark,1/30)
    first = correction.gamma
    assert 1 < first < 2.2
    for i in range(2,121): correction.apply(dark,i/30)
    assert first < correction.gamma <= 2.2
    for i in range(121,301): result = correction.apply(bright,i/30)
    assert result is bright


@pytest.mark.parametrize('mode', ['auto','smooth','smooth_bright'])
def test_camera_mode_settings_roundtrip_and_invalid_value_falls_back(tmp_path, mode):
    store = SettingsStore(tmp_path/'settings.json')
    value = replace(Settings(),camera_mode=mode)
    store.save(value)
    assert store.load() == value
    assert Settings.from_dict({'camera_mode':'unknown'}).camera_mode == 'auto'
    assert Settings.from_dict({}).camera_mode == 'auto'


def test_source_manager_passes_mode_to_camera_but_phone_retains_its_source():
    manager = SourceManager()
    manager.devices = (CameraDevice('camera',0,cv2.CAP_MSMF,'Camera',sources=(CameraSource(0,cv2.CAP_MSMF,'physical-camera'),)),)
    camera = manager.candidates(Settings(camera_mode='smooth_bright'))[0]
    assert camera.camera_mode == 'smooth_bright'
    assert not hasattr(manager.candidates(Settings(source='scrcpy',camera_mode='smooth_bright'))[0],'camera_mode')


@pytest.mark.parametrize('mode,virtual,acquires,brightens', [
    ('auto',False,False,False), ('smooth',False,True,False),
    ('smooth_bright',False,True,True), ('smooth_bright',True,False,False),
])
def test_camera_activation_scopes_mode_to_physical_source(monkeypatch,tmp_path,mode,virtual,acquires,brightens):
    native = Control()
    monkeypatch.setattr('rehand.camera.capture.CameraPriorityLease',lambda path:CameraPriorityLease(path,control_factory=native))
    source = CameraService(profile_path=tmp_path/'profile.json',camera_mode=mode,is_virtual=virtual,
                           device_sources=(CameraSource(0,cv2.CAP_MSMF,'physical-camera'),))
    monkeypatch.setattr(source,'_start_reader',lambda capture:None)
    class Capture:
        released = False
        def release(self): self.released = True
    capture = Capture()
    source._activate(capture,CameraCandidate(cv2.CAP_MSMF,'MJPG',1280,720,30,30))
    assert (source._priority_lease is not None) == acquires
    assert (source._brightener is not None) == brightens
    source.close()
    assert capture.released and native.value == 1


def test_unsupported_priority_keeps_camera_ready_and_explains_fallback(monkeypatch,tmp_path):
    def unsupported(*_): raise OSError('NotSupported')
    monkeypatch.setattr('rehand.camera.capture.CameraPriorityLease',unsupported)
    source = CameraService(profile_path=tmp_path/'profile.json',camera_mode='smooth',
                           device_sources=(CameraSource(0,cv2.CAP_MSMF,'physical-camera'),))
    monkeypatch.setattr(source,'_start_reader',lambda capture:None)
    capture = type('Capture',(),{'release':lambda self:None})()
    try:
        status = source._activate(capture,CameraCandidate(cv2.CAP_MSMF,'MJPG',1280,720,30,30))
        assert status.ready and 'автоматика' in status.warning
    finally: source.close()
