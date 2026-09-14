from __future__ import annotations

import math
import time

import cv2
import numpy as np

from ..state import AppMode, DashboardState
from .animations import AnimatedValue, ease_out_cubic
from .components import (
    UnicodeTextRenderer,
    cover_resize,
    draw_progress_ring,
    rounded_rectangle,
    translucent_panel,
)
from .theme import THEME


HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)


class DashboardRenderer:
    HEADER_HEIGHT = 62
    SIDEBAR_WIDTH = 270

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.text = UnicodeTextRenderer()
        self.pause_animation = AnimatedValue()
        self.hand_animation = AnimatedValue()
        self.toast_animation = AnimatedValue()
        self._last_gesture = ""
        self._gesture_changed_at = 0.0
        self.hit_regions: dict[str, tuple[int, int, int, int]] = {}
        self._source_size = (width, height)
        self._base_canvas = np.full(
            (self.height, self.width, 3), THEME.background, dtype=np.uint8
        )

    @property
    def stage_rect(self) -> tuple[int, int, int, int]:
        return (0, self.HEADER_HEIGHT, self.width - self.SIDEBAR_WIDTH, self.height)

    def draw(
        self,
        frame,
        state: DashboardState,
        hand_landmarks=None,
        work_zone=((0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)),
        now: float | None = None,
    ):
        now = time.monotonic() if now is None else now
        canvas = self._base_canvas.copy()
        stage_left, stage_top, stage_right, stage_bottom = self.stage_rect
        stage_width, stage_height = stage_right - stage_left, stage_bottom - stage_top
        self._source_size = (frame.shape[1], frame.shape[0])
        camera = cover_resize(frame, stage_width, stage_height)
        shaded_camera = cv2.convertScaleAbs(camera, alpha=0.82)
        cv2.add(shaded_camera, (3, 2, 1, 0), shaded_camera)
        canvas[stage_top:stage_bottom, stage_left:stage_right] = shaded_camera

        self.pause_animation.set_target(0.0 if state.hand.enabled else 1.0)
        pause_alpha = self.pause_animation.update(now)
        if pause_alpha > 0.01:
            amber = np.full_like(camera, (22, 55, 66))
            current = canvas[stage_top:stage_bottom, stage_left:stage_right]
            canvas[stage_top:stage_bottom, stage_left:stage_right] = cv2.addWeighted(
                current, 1.0 - pause_alpha * 0.34, amber, pause_alpha * 0.34, 0
            )

        self._draw_header(canvas, state)
        self._draw_frame_corners(canvas, hand_landmarks, state.hand.edge_warning)
        self.hand_animation.set_target(1.0 if hand_landmarks is not None else 0.0)
        self.hand_animation.update(now)
        if hand_landmarks is not None and state.show_landmarks:
            self._draw_hand(canvas, hand_landmarks, now)
        self._draw_interaction_cursor(canvas, state, hand_landmarks, now)
        self._draw_camera_status(canvas, state)
        self._draw_gesture_toast(canvas, state, now)
        self._draw_gesture_guide(canvas, state)
        self._draw_sidebar(canvas, state)
        if state.camera_panel_open:
            self._draw_camera_picker(canvas, state)
        return canvas

    def _draw_header(self, image, state: DashboardState) -> None:
        cv2.rectangle(image, (0, 0), (self.width, self.HEADER_HEIGHT), THEME.header, -1)
        cv2.line(image, (0, self.HEADER_HEIGHT - 1), (self.width, self.HEADER_HEIGHT - 1), THEME.border, 1)
        rounded_rectangle(image, (18, 14, 52, 48), THEME.accent, 11)
        self.text.draw(image, "R", (29, 20), 18, (8, 25, 26), True)
        self.text.draw(image, "reHand", (64, 18), 21, THEME.text, True)

        labels = (("HAND_MODE", "Рука", AppMode.HAND), ("CURSOR_MODE", "Взгляд", AppMode.CURSOR), ("HEATMAP_MODE", "Тепловая карта", AppMode.HEATMAP))
        widths = (82, 92, 154)
        total = sum(widths)
        start_x = (self.width - total) // 2
        self.hit_regions = {}
        for (action, label, mode), width in zip(labels, widths):
            rect = (start_x, 13, start_x + width, 49)
            if state.mode == mode:
                rounded_rectangle(image, rect, THEME.surface_hover, 10)
                rounded_rectangle(image, rect, THEME.accent, 10, 1)
            self.text.draw(image, label, (start_x + 14, 22), 13, THEME.text if state.mode == mode else THEME.muted, state.mode == mode)
            self.hit_regions[action] = rect
            start_x += width
        self.text.draw(image, "F — весь экран   H — скрыть панель   Esc — выход", (self.width - 360, 23), 11, THEME.subtle)

    def _draw_frame_corners(self, image, landmarks, edge_warning: bool = False) -> None:
        left, top, right, bottom = self.stage_rect
        inset, length = 12, 24
        left += inset
        right -= inset
        top += inset
        bottom -= inset
        color = THEME.accent_blue
        for x, x_dir in ((left, 1), (right, -1)):
            for y, y_dir in ((top, 1), (bottom, -1)):
                cv2.line(image, (x, y), (x + x_dir * length, y), color, 1, cv2.LINE_AA)
                cv2.line(image, (x, y), (x, y + y_dir * length), color, 1, cv2.LINE_AA)
        if not edge_warning:
            return
        side = "top"
        if landmarks is not None:
            support = [landmarks.landmark[index] for index in (0, 5, 9, 13, 17)]
            center_x = sum(point.x for point in support) / len(support)
            center_y = sum(point.y for point in support) / len(support)
            side = min(
                ((center_x, "left"), (1.0 - center_x, "right"), (center_y, "top"), (1.0 - center_y, "bottom")),
                key=lambda item: item[0],
            )[1]
        overlay = image.copy()
        thickness = 16
        if side == "left":
            cv2.rectangle(overlay, (0, self.HEADER_HEIGHT), (thickness, self.height), THEME.warning, -1)
        elif side == "right":
            cv2.rectangle(overlay, (right - thickness, self.HEADER_HEIGHT), (right, self.height), THEME.warning, -1)
        elif side == "bottom":
            cv2.rectangle(overlay, (0, bottom - thickness), (right, bottom), THEME.warning, -1)
        else:
            cv2.rectangle(overlay, (0, self.HEADER_HEIGHT), (right, self.HEADER_HEIGHT + thickness), THEME.warning, -1)
        cv2.addWeighted(overlay, 0.28, image, 0.72, 0, image)

    def _normalized_to_screen(self, x: float, y: float) -> tuple[int, int]:
        stage_left, stage_top, stage_right, stage_bottom = self.stage_rect
        stage_width = stage_right - stage_left
        stage_height = stage_bottom - stage_top
        source_width, source_height = self._source_size
        scale = max(stage_width / max(1, source_width), stage_height / max(1, source_height))
        crop_x = (source_width * scale - stage_width) / 2.0
        crop_y = (source_height * scale - stage_height) / 2.0
        return (
            int(round(stage_left + x * source_width * scale - crop_x)),
            int(round(stage_top + y * source_height * scale - crop_y)),
        )

    def _landmark_to_screen(self, landmark) -> tuple[int, int]:
        return self._normalized_to_screen(landmark.x, landmark.y)

    def screen_to_normalized(self, x: int, y: int) -> tuple[float, float]:
        stage_left, stage_top, stage_right, stage_bottom = self.stage_rect
        stage_width = stage_right - stage_left
        stage_height = stage_bottom - stage_top
        source_width, source_height = self._source_size
        scale = max(stage_width / max(1, source_width), stage_height / max(1, source_height))
        crop_x = (source_width * scale - stage_width) / 2.0
        crop_y = (source_height * scale - stage_height) / 2.0
        normalized_x = (x - stage_left + crop_x) / max(1.0, source_width * scale)
        normalized_y = (y - stage_top + crop_y) / max(1.0, source_height * scale)
        return max(0.0, min(1.0, normalized_x)), max(0.0, min(1.0, normalized_y))

    def _draw_hand(self, image, landmarks, now: float) -> None:
        # The pipeline already supplies a pose fused to the current camera
        # frame. A second interpolation here only makes the skeleton trail.
        points = [self._landmark_to_screen(point) for point in landmarks.landmark]
        pulse = 0.55 + 0.45 * math.sin(now * 4.0)
        line_color = tuple(int(base * (0.78 + pulse * 0.22)) for base in THEME.accent)
        for start, end in HAND_CONNECTIONS:
            cv2.line(image, points[start], points[end], line_color, 2, cv2.LINE_AA)
        for index, point in enumerate(points):
            radius = 5 if index in (4, 8, 12, 16, 20) else 3
            cv2.circle(image, point, radius + 2, (30, 43, 28), -1, cv2.LINE_AA)
            cv2.circle(image, point, radius, THEME.accent, -1, cv2.LINE_AA)

    def _draw_interaction_cursor(self, image, state: DashboardState, landmarks, now: float) -> None:
        if landmarks is None:
            return
        support = [landmarks.landmark[index] for index in (0, 5, 9, 13, 17)]
        center = self._normalized_to_screen(
            sum(point.x for point in support) / len(support),
            sum(point.y for point in support) / len(support),
        )
        captured = state.hand.current_gesture in ("Объект захвачен", "Перетаскивание")
        pinch = state.hand.current_gesture == "Щипок"
        radius = 13 if captured else 17 if pinch else 10
        glow = image.copy()
        cv2.circle(glow, center, radius + 12, THEME.accent, -1, cv2.LINE_AA)
        cv2.addWeighted(glow, 0.12, image, 0.88, 0, image)
        cv2.circle(image, center, radius, THEME.accent, 3 if captured else 2, cv2.LINE_AA)
        if captured:
            cv2.circle(image, center, 4, THEME.text, -1, cv2.LINE_AA)
        release_age = now - state.hand.release_pulse
        if state.hand.release_pulse > 0.0 and 0.0 <= release_age <= 0.18:
            progress = ease_out_cubic(release_age / 0.18)
            cv2.circle(
                image,
                center,
                int(15 + progress * 28),
                THEME.accent_blue,
                max(1, int(3 * (1.0 - progress))),
                cv2.LINE_AA,
            )

    def _draw_camera_status(self, image, state: DashboardState) -> None:
        status_rect = (18, 76, 212, 112)
        translucent_panel(image, status_rect, THEME.panel, 0.82, 18, THEME.border)
        color = THEME.success if state.hand.enabled else THEME.warning
        cv2.circle(image, (36, 94), 5, color, -1, cv2.LINE_AA)
        label = "Управление активно" if state.hand.enabled else "Управление на паузе"
        self.text.draw(image, label, (49, 84), 12, THEME.text, True)
        fps_text = f"{state.camera_fps:.0f} FPS" if state.camera_fps > 0 else "— FPS"
        resolution = f"{state.camera.width}×{state.camera.height} · {fps_text}"
        width = 182
        rect = (self.width - self.SIDEBAR_WIDTH - width - 18, 76, self.width - self.SIDEBAR_WIDTH - 18, 112)
        translucent_panel(image, rect, THEME.panel, 0.82, 18, THEME.border)
        self.text.draw(image, resolution, (rect[0] + 15, 84), 11, THEME.muted)

    def _draw_gesture_toast(self, image, state: DashboardState, now: float) -> None:
        if state.hand.current_gesture != self._last_gesture:
            self._last_gesture = state.hand.current_gesture
            self._gesture_changed_at = now
        transition = ease_out_cubic((now - self._gesture_changed_at) / 0.18)
        self.toast_animation.set_target(1.0)
        alpha = self.toast_animation.update(now)
        center_x = (self.width - self.SIDEBAR_WIDTH) // 2
        width, height = 430, 76
        base_top = self.height - 76 - 12 - height
        top = int(base_top + (1.0 - transition) * 10)
        alpha *= 0.72 + transition * 0.28
        rect = (center_x - width // 2, top, center_x + width // 2, top + height)
        translucent_panel(image, rect, THEME.panel, 0.88 * alpha, 18, THEME.border)
        icon = "!" if state.hand.edge_warning or state.hand.gesture_warning else "V" if state.hand.v_progress > 0 else "●"
        self.text.draw(image, icon, (rect[0] + 18, top + 19), 24, state.hand.gesture_color, True)
        self.text.draw(image, state.hand.current_gesture, (rect[0] + 62, top + 14), 16, THEME.text, True)
        self.text.draw(image, state.hand.gesture_detail, (rect[0] + 62, top + 41), 11, THEME.muted)
        if state.hand.v_progress > 0:
            draw_progress_ring(image, (rect[2] - 35, top + 38), 19, state.hand.v_progress, THEME.accent, THEME.border, 4)

    def _draw_gesture_guide(self, image, state: DashboardState) -> None:
        stage_right = self.width - self.SIDEBAR_WIDTH
        rect = (18, self.height - 76, stage_right - 18, self.height - 16)
        translucent_panel(image, rect, THEME.panel, 0.82, 16, THEME.border)
        items = (
            ("↗", "Перемещение", "Ладонь"),
            ("○", "Клик / захват", "Щипок: коротко / удерживать"),
            ("↕", "Прокрутка", "Большой палец"),
            ("V", "Пауза", "V-жест"),
        )
        item_width = (rect[2] - rect[0]) // len(items)
        for index, (icon, title, hint) in enumerate(items):
            left = rect[0] + index * item_width
            if index:
                cv2.line(image, (left, rect[1] + 12), (left, rect[3] - 12), THEME.border, 1)
            self.text.draw(image, icon, (left + 15, rect[1] + 15), 18, THEME.accent)
            self.text.draw(image, title, (left + 46, rect[1] + 11), 12, THEME.text, True)
            self.text.draw(image, hint, (left + 46, rect[1] + 32), 10, THEME.muted)

    def _draw_sidebar(self, image, state: DashboardState) -> None:
        left = self.width - self.SIDEBAR_WIDTH
        cv2.rectangle(image, (left, self.HEADER_HEIGHT), (self.width, self.height), THEME.panel, -1)
        cv2.line(image, (left, self.HEADER_HEIGHT), (left, self.height), THEME.border, 1)
        x = left + 18
        self.text.draw(image, "СОСТОЯНИЕ", (x, 84), 10, THEME.subtle, True)
        state_rect = (x, 108, self.width - 18, 174)
        translucent_panel(image, state_rect, THEME.surface, 0.95, 15, THEME.border)
        has_warning = state.hand.edge_warning or state.hand.gesture_warning
        color = THEME.warning if has_warning else THEME.success if state.hand.enabled else THEME.warning
        cv2.circle(image, (x + 18, 130), 5, color, -1, cv2.LINE_AA)
        status_label = (
            "Ладонь у края"
            if state.hand.edge_warning
            else "Пальцы у края"
            if state.hand.gesture_warning
            else "Включено" if state.hand.enabled else "Пауза"
        )
        status_detail = (
            "Движение приостановлено"
            if state.hand.edge_warning
            else "Движение остаётся активным"
            if state.hand.gesture_warning
            else "Курсор следует за рукой"
            if state.hand.enabled
            else "Покажите V для включения"
        )
        self.text.draw(image, status_label, (x + 32, 119), 14, THEME.text, True)
        self.text.draw(image, status_detail, (x + 18, 146), 10, THEME.muted)

        self.text.draw(image, "ДИАГНОСТИКА", (x, 196), 10, THEME.subtle, True)
        values = (
            ("КАМЕРА", f"{state.camera_fps:.0f}" if state.camera_fps > 0 else "—"),
            ("ИСТОЧНИК", f"{state.source_fps:.0f}" if state.source_fps > 0 else "—"),
            ("КУРСОР", f"{state.cursor_fps:.0f}" if state.cursor_fps > 0 else "—"),
            ("СКЕЛЕТ", f"{state.landmark_fps:.0f}" if state.landmark_fps > 0 else "—"),
            ("КАДР", f"{state.frame_age_ms:.0f} мс"),
            ("ЗАДЕРЖКА", f"{state.latency_ms:.0f} мс"),
        )
        for index, (label, value) in enumerate(values):
            col, row = index % 2, index // 2
            card_left = x + col * 118
            card_top = 220 + row * 55
            rounded_rectangle(image, (card_left, card_top, card_left + 108, card_top + 46), THEME.surface, 12)
            self.text.draw(image, label, (card_left + 11, card_top + 10), 9, THEME.subtle, True)
            self.text.draw(image, value, (card_left + 11, card_top + 26), 12, THEME.text, True)

        self.text.draw(image, "БЫСТРЫЕ НАСТРОЙКИ", (x, 391), 10, THEME.subtle, True)
        rows = (
            ("TOGGLE_INVERSE", "Зеркальное движение", state.inverse),
            ("TOGGLE_LANDMARKS", "Скелет руки", state.show_landmarks),
        )
        for index, (action, label, enabled) in enumerate(rows):
            top = 416 + index * 43
            self.text.draw(image, label, (x, top + 4), 11, THEME.text)
            rect = (self.width - 58, top, self.width - 20, top + 22)
            rounded_rectangle(image, rect, THEME.accent if enabled else THEME.border, 11)
            knob_x = rect[2] - 11 if enabled else rect[0] + 11
            cv2.circle(image, (knob_x, top + 11), 8, (245, 245, 245), -1, cv2.LINE_AA)
            self.hit_regions[action] = rect

        self.text.draw(image, "Скорость прокрутки", (x, 510), 11, THEME.text)
        minus_rect = (self.width - 110, 502, self.width - 78, 534)
        plus_rect = (self.width - 52, 502, self.width - 20, 534)
        for action, rect, label in (("SPEED_DOWN", minus_rect, "−"), ("SPEED_UP", plus_rect, "+")):
            rounded_rectangle(image, rect, THEME.surface_hover, 9)
            self.text.draw(image, label, (rect[0] + 10, rect[1] + 4), 16, THEME.text, True)
            self.hit_regions[action] = rect
        self.text.draw(image, str(state.scroll_speed), (self.width - 75, 509), 11, THEME.muted, True)
        camera_rect = (x, 558, self.width - 18, 608)
        rounded_rectangle(image, camera_rect, THEME.surface_hover, 12)
        self.text.draw(image, "Выбрать камеру", (x + 14, 570), 11, THEME.text, True)
        camera_name = state.camera.device_name or "Текущая камера"
        self.text.draw(image, camera_name[:28], (x + 14, 590), 9, THEME.muted)
        self.hit_regions["CAMERA_PICKER"] = camera_rect

    def _draw_camera_picker(self, image, state: DashboardState) -> None:
        stage_left, stage_top, stage_right, stage_bottom = self.stage_rect
        overlay = image.copy()
        cv2.rectangle(overlay, (stage_left, stage_top), (stage_right, stage_bottom), THEME.background, -1)
        cv2.addWeighted(overlay, 0.64, image, 0.36, 0, image)
        width = 820
        left = max(24, (stage_right - width) // 2)
        top = 88
        bottom = min(stage_bottom - 24, top + 550)
        translucent_panel(image, (left, top, left + width, bottom), THEME.panel, 0.98, 22, THEME.border)
        self.text.draw(image, "Камера и разрешение", (left + 28, top + 22), 22, THEME.text, True)
        self.text.draw(image, "Стандартный режим: 1280×720 · 30 FPS", (left + 28, top + 55), 11, THEME.muted)
        close_rect = (left + width - 54, top + 20, left + width - 20, top + 54)
        rounded_rectangle(image, close_rect, THEME.surface_hover, 9)
        self.text.draw(image, "×", (close_rect[0] + 10, close_rect[1] + 2), 20, THEME.text, True)
        self.hit_regions["CAMERA_PICKER_CLOSE"] = close_rect

        devices = tuple(state.camera_devices)[:5]
        if not devices:
            self.text.draw(image, "Камеры не найдены", (left + 28, top + 112), 16, THEME.warning, True)
            self.text.draw(image, "Подключите USB-камеру или телефон и повторите запуск", (left + 28, top + 145), 11, THEME.muted)
            return
        divider_x = left + 370
        cv2.line(image, (divider_x, top + 88), (divider_x, bottom - 28), THEME.border, 1)
        self.text.draw(image, "КАМЕРЫ", (left + 28, top + 91), 10, THEME.subtle, True)
        self.text.draw(image, "РАЗРЕШЕНИЕ", (divider_x + 28, top + 91), 10, THEME.subtle, True)

        row_top = top + 116
        for index, device in enumerate(devices):
            item_top = row_top + index * 61
            active = device.id == state.selected_camera_id
            selected = device.id == state.camera_picker_device_id
            rect = (left + 24, item_top, divider_x - 24, item_top + 50)
            rounded_rectangle(image, rect, THEME.surface_hover if selected else THEME.surface, 12)
            if selected:
                rounded_rectangle(image, rect, THEME.accent, 14, 2)
            cv2.circle(image, (rect[0] + 20, item_top + 25), 5, THEME.success if active else THEME.muted, -1, cv2.LINE_AA)
            self.text.draw(image, device.name[:34], (rect[0] + 36, item_top + 7), 12, THEME.text, True)
            detail = "Подключена" if active else "Выбрать разрешение"
            self.text.draw(image, detail, (rect[0] + 36, item_top + 29), 9, THEME.accent_blue if active else THEME.muted)
            if not state.camera_switching:
                self.hit_regions[f"CAMERA_DEVICE:{device.id}"] = rect

        options = tuple(state.camera_resolutions)[:10]
        option_left = divider_x + 28
        option_top = top + 116
        option_width = 178
        for index, camera_format in enumerate(options):
            col, row = index % 2, index // 2
            item_left = option_left + col * 196
            item_top = option_top + row * 61
            active = (
                state.camera_picker_device_id == state.selected_camera_id
                and camera_format.width == state.camera.width
                and camera_format.height == state.camera.height
            )
            rect = (item_left, item_top, item_left + option_width, item_top + 50)
            rounded_rectangle(image, rect, THEME.surface_hover if active else THEME.surface, 12)
            if active:
                rounded_rectangle(image, rect, THEME.success, 12, 2)
            self.text.draw(
                image,
                f"{camera_format.width}×{camera_format.height}",
                (item_left + 14, item_top + 9),
                12,
                THEME.text,
                True,
            )
            self.text.draw(
                image,
                "Текущий режим" if active else "Проверить и включить",
                (item_left + 14, item_top + 30),
                8,
                THEME.success if active else THEME.muted,
            )
            if not state.camera_switching:
                self.hit_regions[
                    f"CAMERA_RESOLUTION:{camera_format.width}x{camera_format.height}"
                ] = rect

        if state.camera_switching:
            self.text.draw(image, "Проверяем выбранный режим…", (divider_x + 28, bottom - 42), 11, THEME.accent, True)
        elif state.camera_message:
            self.text.draw(image, state.camera_message[:58], (divider_x + 28, bottom - 42), 10, THEME.warning)

    def hit_test(self, x: int, y: int) -> str | None:
        for action, (left, top, right, bottom) in self.hit_regions.items():
            if left <= x <= right and top <= y <= bottom:
                return action
        return None
