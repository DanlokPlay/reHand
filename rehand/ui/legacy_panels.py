from __future__ import annotations

import cv2


class ControlPanel:
    def __init__(self, mode_name, mode_color):
        self.panel_width = 200
        self.panel_height = 220
        self.key_size = 40
        self.key_margin = 5
        self.mode_name = mode_name
        self.mode_color = mode_color
        self.buttons = {}
        self.active_buttons = {}
        self.show_button_rect = None

    def update_buttons(self):
        pass

    def _layout_grid_size(self):
        if not self.active_buttons:
            return 1, 1
        max_col = 0
        max_row = 0
        for btn_data in self.active_buttons.values():
            col = btn_data.get("col", 0)
            row = btn_data.get("row", 0)
            colspan = max(1, btn_data.get("colspan", 1))
            max_col = max(max_col, col + colspan)
            max_row = max(max_row, row + 1)
        return max_col, max_row

    def draw(self, image, panel_visible=True, scale_factor=1.0):
        h, w = image.shape[:2]
        self.update_buttons()
        cols, rows = self._layout_grid_size()
        panel_margin_base = 10
        header_height_base = 30
        inner_padding_base = 10
        available_w = max(1, w - panel_margin_base * 2)
        available_h = max(1, h - panel_margin_base * 2)
        base_panel_width = max(
            self.panel_width,
            inner_padding_base * 2
            + cols * self.key_size
            + max(0, cols - 1) * self.key_margin,
        )
        base_panel_height = max(
            self.panel_height,
            header_height_base
            + inner_padding_base
            + rows * self.key_size
            + max(0, rows - 1) * self.key_margin
            + 10,
        )
        fit_scale = min(
            available_w / base_panel_width, available_h / base_panel_height, 1.0
        )
        scale_factor = max(0.55, min(scale_factor, fit_scale))
        scaled_panel_width = int(self.panel_width * scale_factor)
        scaled_panel_height = int(self.panel_height * scale_factor)
        scaled_key_size = max(18, int(self.key_size * scale_factor))
        scaled_key_margin = max(2, int(self.key_margin * scale_factor))
        scaled_padding = max(6, int(inner_padding_base * scale_factor))
        scaled_header_height = max(24, int(header_height_base * scale_factor))
        scaled_font_scale = 0.7 * scale_factor
        if not panel_visible:
            small_btn_x = int(10 * scale_factor)
            small_btn_y = h - int(50 * scale_factor)
            small_btn_width = int(60 * scale_factor)
            small_btn_height = int(40 * scale_factor)
            cv2.rectangle(
                image,
                (small_btn_x, small_btn_y),
                (small_btn_x + small_btn_width, small_btn_y + small_btn_height),
                (50, 150, 200),
                -1,
            )
            cv2.rectangle(
                image,
                (small_btn_x, small_btn_y),
                (small_btn_x + small_btn_width, small_btn_y + small_btn_height),
                (255, 255, 255),
                1,
            )
            cv2.putText(
                image,
                "Show",
                (
                    small_btn_x + int(10 * scale_factor),
                    small_btn_y + int(25 * scale_factor),
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                scaled_font_scale * 0.7,
                (255, 255, 255),
                1,
            )
            self.show_button_rect = (
                small_btn_x,
                small_btn_y,
                small_btn_width,
                small_btn_height,
            )
            return image
        scaled_panel_width = max(
            scaled_panel_width,
            scaled_padding * 2
            + cols * scaled_key_size
            + max(0, cols - 1) * scaled_key_margin,
        )
        scaled_panel_height = max(
            scaled_panel_height,
            scaled_header_height
            + scaled_padding
            + rows * scaled_key_size
            + max(0, rows - 1) * scaled_key_margin
            + scaled_padding,
        )
        panel_x = min(
            max(8, int(10 * scale_factor)), max(0, w - scaled_panel_width - 4)
        )
        panel_y = min(
            max(8, h - scaled_panel_height - int(10 * scale_factor)),
            max(0, h - scaled_panel_height - 4),
        )
        overlay = image.copy()
        cv2.rectangle(
            overlay,
            (panel_x, panel_y),
            (panel_x + scaled_panel_width, panel_y + scaled_panel_height),
            (30, 30, 30),
            -1,
        )
        cv2.addWeighted(overlay, 0.7, image, 0.3, 0, image)
        cv2.rectangle(
            image,
            (panel_x, panel_y),
            (panel_x + scaled_panel_width, panel_y + scaled_panel_height),
            self.mode_color,
            2,
        )
        cv2.putText(
            image,
            f"MODE: {self.mode_name.upper()}",
            (panel_x + scaled_padding, panel_y + int(scaled_header_height * 0.7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            scaled_font_scale * 0.8,
            self.mode_color,
            1,
        )
        for key_name, btn_data in self.active_buttons.items():
            row = btn_data.get("row", 0)
            col = btn_data.get("col", 0)
            colspan = btn_data.get("colspan", 1)
            x = panel_x + scaled_padding + col * (scaled_key_size + scaled_key_margin)
            y = (
                panel_y
                + scaled_header_height
                + row * (scaled_key_size + scaled_key_margin)
            )
            width = scaled_key_size * colspan + scaled_key_margin * (colspan - 1)
            btn_data["x"] = x
            btn_data["y"] = y
            btn_data["width"] = width
            btn_data["height"] = scaled_key_size
            color = self.get_button_color(key_name, btn_data)
            cv2.rectangle(image, (x, y), (x + width, y + scaled_key_size), color, -1)
            cv2.rectangle(
                image, (x, y), (x + width, y + scaled_key_size), (255, 255, 255), 1
            )
            button_text = btn_data.get("label", key_name)
            font_scale = min(0.55 * scale_factor, 0.6)
            while font_scale > 0.25:
                text_size = cv2.getTextSize(
                    button_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1
                )[0]
                if text_size[0] <= width - 8:
                    break
                font_scale -= 0.05
            text_size = cv2.getTextSize(
                button_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1
            )[0]
            text_x = x + (width - text_size[0]) // 2
            text_y = y + (scaled_key_size + text_size[1]) // 2
            brightness = 0.299 * color[2] + 0.587 * color[1] + 0.114 * color[0]
            text_color = (0, 0, 0) if brightness > 150 else (255, 255, 255)
            outline_color = (255, 255, 255) if text_color == (0, 0, 0) else (0, 0, 0)
            cv2.putText(
                image,
                button_text,
                (text_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                outline_color,
                2,
            )
            cv2.putText(
                image,
                button_text,
                (text_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                text_color,
                1,
            )
        return image

    def get_button_color(self, key_name, btn_data):
        if key_name == "ESC":
            return (80, 80, 200)
        elif key_name == "H":
            return (100, 100, 100)
        elif key_name == "SHOW":
            return (50, 150, 200)
        elif key_name == "FULL":
            return (200, 150, 50)
        else:
            return self.mode_color

    def get_button_at_position(self, x, y, panel_visible=True):
        if not panel_visible:
            if self.show_button_rect:
                btn_x, btn_y, btn_width, btn_height = self.show_button_rect
                if btn_x <= x <= btn_x + btn_width and btn_y <= y <= btn_y + btn_height:
                    return "SHOW", {"key": "SHOW", "label": "Show Panel"}
            return None, None
        for key_name, btn_data in self.active_buttons.items():
            if "x" in btn_data and "y" in btn_data:
                btn_x = btn_data["x"]
                btn_y = btn_data["y"]
                btn_width = btn_data["width"]
                btn_height = btn_data["height"]
                if btn_x <= x <= btn_x + btn_width and btn_y <= y <= btn_y + btn_height:
                    return key_name, btn_data
        return None, None

class HeatmapControlPanel(ControlPanel):
    def __init__(self):
        super().__init__("HEATMAP", (255, 100, 200))
        self.setup_buttons()

    def setup_buttons(self):
        self.buttons = {
            "MODE": {"label": "Cursor Mode", "row": 0, "col": 0, "colspan": 2},
            "START": {"label": "Start/Stop", "row": 1, "col": 0, "colspan": 2},
            "CALIB": {"label": "Calibrate", "row": 2, "col": 0, "colspan": 2},
            "PARTIAL": {"label": "Partial Cal", "row": 3, "col": 0, "colspan": 2},
            "GAZE_INDICATOR": {
                "label": "Floating Gaze",
                "row": 4,
                "col": 0,
                "colspan": 2,
            },
            "HEATMAP_FLOAT": {
                "label": "Floating Heatmap",
                "row": 5,
                "col": 0,
                "colspan": 2,
            },
            "GRID+": {"label": "Grid+", "row": 6, "col": 0},
            "GRID-": {"label": "Grid-", "row": 6, "col": 1},
            "FULL": {"label": "Fullscreen", "row": 7, "col": 0, "colspan": 2},
            "SAVE": {"label": "Save Data", "row": 8, "col": 0, "colspan": 2},
            "H": {"label": "Hide", "row": 9, "col": 0},
            "ESC": {"label": "Exit", "row": 9, "col": 1},
        }
        self.active_buttons = self.buttons.copy()
        self.panel_height = 440

    def update_buttons(self):
        self.active_buttons = self.buttons.copy()

    def get_button_color(self, key_name, btn_data):
        if key_name == "GAZE_INDICATOR":
            return (255, 215, 0)
        return super().get_button_color(key_name, btn_data)


class CursorControlPanel(ControlPanel):
    def __init__(self):
        super().__init__("CURSOR", (100, 255, 100))
        self.setup_buttons()

    def setup_buttons(self):
        self.buttons = {
            "MODE": {"label": "Hand Mode", "row": 0, "col": 0, "colspan": 2},
            "CALIB": {"label": "Calibrate", "row": 1, "col": 0, "colspan": 2},
            "CALIB_HEAD": {"label": "Calibrate Head", "row": 2, "col": 0, "colspan": 2},
            "PARTIAL": {"label": "Partial Cal", "row": 3, "col": 0, "colspan": 2},
            "FULL": {"label": "Fullscreen", "row": 4, "col": 0, "colspan": 2},
            "H": {"label": "Hide", "row": 5, "col": 0},
            "ESC": {"label": "Exit", "row": 5, "col": 1},
        }
        self.active_buttons = self.buttons.copy()
        self.panel_height = 320

    def update_buttons(self):
        self.active_buttons = self.buttons.copy()

