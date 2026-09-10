import cv2

from rehand.camera.devices import _device_id


def test_usb_device_id_is_stable_across_windows_backends():
    msmf = _device_id("msmf-path", cv2.CAP_MSMF, 0, "Phone", 0x1234, 0x5678)
    dshow = _device_id("dshow-path", cv2.CAP_DSHOW, 2, "Phone", 0x1234, 0x5678)

    assert msmf == dshow == "usb:1234:5678:phone"


def test_virtual_camera_without_usb_ids_keeps_backend_identity():
    assert _device_id("", cv2.CAP_DSHOW, 1, "OBS") == f"opencv:{cv2.CAP_DSHOW}:1"
