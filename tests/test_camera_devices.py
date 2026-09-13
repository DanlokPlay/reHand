import cv2

from rehand.camera import CameraDevice, CameraSource
from rehand.camera.devices import _device_id, _merge_camera_devices


def test_usb_device_id_is_stable_across_windows_backends():
    msmf = _device_id("msmf-path", cv2.CAP_MSMF, 0, "Phone", 0x1234, 0x5678)
    dshow = _device_id("dshow-path", cv2.CAP_DSHOW, 2, "Phone", 0x1234, 0x5678)

    assert msmf == dshow == "usb:1234:5678:phone"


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
