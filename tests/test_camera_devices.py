import cv2

from rehand.camera import CameraDevice, CameraSource
from rehand.camera.devices import _device_id, _merge_camera_devices
from rehand.camera.selection import resolve_camera_device


def test_usb_device_id_is_stable_across_windows_backends():
    msmf = _device_id("msmf-path", cv2.CAP_MSMF, 0, "Phone", 0x1234, 0x5678)
    dshow = _device_id("dshow-path", cv2.CAP_DSHOW, 2, "Phone", 0x1234, 0x5678)

    assert msmf == dshow == "usb:1234:5678:phone"


def test_two_identical_usb_webcams_remain_distinct_across_backend_merging():
    devices = []
    for instance in ('camera-one', 'camera-two'):
        for backend, category in ((cv2.CAP_MSMF, 'msmf'), (cv2.CAP_DSHOW, 'dshow')):
            path = rf'\\?\usb#vid_1234&pid_5678#{instance}#{{{category}}}\global'
            identity = _device_id(path, backend, len(devices), 'USB Camera', 0x1234, 0x5678)
            devices.append(CameraDevice(identity, len(devices), backend, 'USB Camera', path,
                                        sources=(CameraSource(len(devices), backend, path),)))
    merged = _merge_camera_devices(devices)
    assert len(merged) == 2
    assert all(len(device.available_sources) == 2 for device in merged)
    assert merged[0].id != merged[1].id
    assert resolve_camera_device(merged, 'usb:1234:5678:usb camera') is None
    assert resolve_camera_device(merged[:1], 'usb:1234:5678:usb camera') == merged[0]
    assert resolve_camera_device(merged, merged[1].id) == merged[1]


def test_virtual_camera_without_usb_ids_keeps_backend_identity():
    assert _device_id("", cv2.CAP_DSHOW, 1, "OBS Virtual Camera") == (
        "virtual:obs virtual camera"
    )


def test_virtual_camera_paths_merge_windows_backend_category_guids():
    msmf_path = r"\\?\root#media#0001#{e5323777-f976-4f5b-9b55-b94699c46e44}\global"
    dshow_path = r"\\?\root#media#0001#{65e8773d-8f56-11d0-a3b9-00a0c9223196}\global"
    msmf_id = _device_id(msmf_path, cv2.CAP_MSMF, 1, "DroidCam Video")
    dshow_id = _device_id(dshow_path, cv2.CAP_DSHOW, 3, "DroidCam Video")
    devices = _merge_camera_devices(
        (
            CameraDevice(
                msmf_id,
                1,
                cv2.CAP_MSMF,
                "DroidCam Video",
                msmf_path,
                sources=(CameraSource(1, cv2.CAP_MSMF, msmf_path),),
            ),
            CameraDevice(
                dshow_id,
                3,
                cv2.CAP_DSHOW,
                "DroidCam Video",
                dshow_path,
                sources=(CameraSource(3, cv2.CAP_DSHOW, dshow_path),),
            ),
        )
    )

    assert msmf_id == dshow_id
    assert len(devices) == 1
    assert {(source.backend, source.index) for source in devices[0].sources} == {
        (cv2.CAP_MSMF, 1),
        (cv2.CAP_DSHOW, 3),
    }
