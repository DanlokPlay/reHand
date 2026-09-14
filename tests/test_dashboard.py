from types import SimpleNamespace

import numpy as np

from rehand.state import CameraStatus, DashboardState
from rehand.ui.dashboard import DashboardRenderer
from rehand.ui.theme import THEME


def test_palette_b_values_are_used():
    assert THEME.background == (26, 9, 7)
    assert THEME.panel == (61, 29, 19)
    assert THEME.surface == (71, 35, 23)
    assert THEME.accent == (255, 125, 71)
    assert THEME.accent_blue == (255, 177, 131)
    assert THEME.text == (255, 243, 240)
    assert THEME.warning == (77, 184, 255)
    assert THEME.danger == (121, 110, 255)


def test_dashboard_camera_picker_exposes_device_actions():
    renderer = DashboardRenderer(1280, 720)
    device = SimpleNamespace(id="usb-phone", name="Телефон USB")
    state = DashboardState(
        camera=CameraStatus(width=1920, height=1080, device_name="Телефон USB"),
        camera_panel_open=True,
        camera_devices=(device,),
        selected_camera_id="usb-phone",
        camera_picker_device_id="usb-phone",
        camera_resolutions=(
            SimpleNamespace(width=1280, height=720),
            SimpleNamespace(width=1920, height=1080),
        ),
        camera_fps=60.0,
        cursor_fps=59.0,
        landmark_fps=24.0,
        screen_width=1920,
        screen_height=1080,
    )

    image = renderer.draw(np.zeros((720, 1280, 3), dtype=np.uint8), state, now=1.0)

    assert image.shape == (720, 1280, 3)
    assert "CAMERA_PICKER_CLOSE" in renderer.hit_regions
    assert "CAMERA_DEVICE:usb-phone" in renderer.hit_regions
    assert "CAMERA_RESOLUTION:1280x720" in renderer.hit_regions


def test_dashboard_replaces_zone_editor_with_camera_picker():
    renderer = DashboardRenderer(1280, 720)
    renderer.draw(np.zeros((720, 1280, 3), dtype=np.uint8), DashboardState(), now=1.0)

    assert "CAMERA_PICKER" in renderer.hit_regions
    assert "EDIT_ZONE" not in renderer.hit_regions
