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
        self._draw_work_zone(canvas, work_zone, state.hand.edge_warning)
        self.hand_animation.set_target(1.0 if hand_landmarks is not None else 0.0)
        self.hand_animation.update(now)
        if hand_landmarks is not None and state.show_landmarks:
            self._draw_hand(canvas, hand_landmarks, now)
        self._draw_camera_status(canvas, state)
        self._draw_gesture_toast(canvas, state, now)
        self._draw_gesture_guide(canvas, state)
        self._draw_sidebar(canvas, state)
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

    def _draw_work_zone(self, image, points, edge_warning: bool = False) -> None:
        mapped = [self._normalized_to_screen(point[0], point[1]) for point in points]
        xs = [point[0] for point in mapped]
        ys = [point[1] for point in mapped]
        left, right, top, bottom = min(xs), max(xs), min(ys), max(ys)
        color = THEME.warning if edge_warning else (112, 108, 56)
        length, gap = 10, 7
        for x in range(left, right, length + gap):
            cv2.line(image, (x, top), (min(x + length, right), top), color, 1, cv2.LINE_AA)
            cv2.line(image, (x, bottom), (min(x + length, right), bottom), color, 1, cv2.LINE_AA)
        for y in range(top, bottom, length + gap):
            cv2.line(image, (left, y), (left, min(y + length, bottom)), color, 1, cv2.LINE_AA)
            cv2.line(image, (right, y), (right, min(y + length, bottom)), color, 1, cv2.LINE_AA)
        panel_right = left + (170 if edge_warning else 246)
        translucent_panel(image, (left + 14, top - 11, panel_right, top + 10), THEME.panel, 0.82, 10)
        label = "ОТОДВИНЬТЕ ЛАДОНЬ ОТ КРАЯ" if edge_warning else "ЗОНА УВЕРЕННОГО РАСПОЗНАВАНИЯ"
        self.text.draw(
            image,
            label,
            (left + 23, top - 7),
            8,
            THEME.warning if edge_warning else THEME.muted,
            True,
        )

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
        points = [self._landmark_to_screen(point) for point in landmarks.landmark]
        pulse = 0.55 + 0.45 * math.sin(now * 4.0)
        line_color = tuple(int(base * (0.78 + pulse * 0.22)) for base in THEME.accent)
        for start, end in HAND_CONNECTIONS:
            cv2.line(image, points[start], points[end], line_color, 2, cv2.LINE_AA)
        for index, point in enumerate(points):
            radius = 5 if index in (4, 8, 12, 16, 20) else 3
            cv2.circle(image, point, radius + 2, (30, 43, 28), -1, cv2.LINE_AA)
            cv2.circle(image, point, radius, THEME.accent, -1, cv2.LINE_AA)

    def _draw_camera_status(self, image, state: DashboardState) -> None:
        status_rect = (18, 76, 212, 112)
        translucent_panel(image, status_rect, THEME.panel, 0.82, 18, THEME.border)
        color = THEME.success if state.hand.enabled else THEME.warning
        cv2.circle(image, (36, 94), 5, color, -1, cv2.LINE_AA)
        label = "Управление активно" if state.hand.enabled else "Управление на паузе"
        self.text.draw(image, label, (49, 84), 12, THEME.text, True)
        fps_text = f"{state.processing_fps:.0f} FPS" if state.processing_fps > 0 else "— FPS"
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
            ("○", "Захват", "Щипок"),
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
            ("КАМЕРА", f"{state.camera.height}p" if state.camera.height else "—"),
            (
                "ЧАСТОТА",
                f"{state.processing_fps:.0f} FPS" if state.processing_fps > 0 else "— FPS",
            ),
            ("РУКА", f"{state.hand.hand_confidence * 100:.0f}%" if state.hand.hand_visible else "—"),
            ("ЗАДЕРЖКА", f"{state.latency_ms:.0f} мс"),
        )
        for index, (label, value) in enumerate(values):
            col, row = index % 2, index // 2
            card_left = x + col * 118
            card_top = 220 + row * 70
            rounded_rectangle(image, (card_left, card_top, card_left + 108, card_top + 60), THEME.surface, 12)
            self.text.draw(image, label, (card_left + 11, card_top + 10), 9, THEME.subtle, True)
            self.text.draw(image, value, (card_left + 11, card_top + 31), 13, THEME.text, True)

        self.text.draw(image, "БЫСТРЫЕ НАСТРОЙКИ", (x, 373), 10, THEME.subtle, True)
        rows = (
            ("TOGGLE_INVERSE", "Зеркальное движение", state.inverse),
            ("TOGGLE_LANDMARKS", "Скелет руки", state.show_landmarks),
        )
        for index, (action, label, enabled) in enumerate(rows):
            top = 400 + index * 49
            self.text.draw(image, label, (x, top + 4), 11, THEME.text)
            rect = (self.width - 58, top, self.width - 20, top + 22)
            rounded_rectangle(image, rect, THEME.accent if enabled else THEME.border, 11)
            knob_x = rect[2] - 11 if enabled else rect[0] + 11
            cv2.circle(image, (knob_x, top + 11), 8, (245, 245, 245), -1, cv2.LINE_AA)
            self.hit_regions[action] = rect

        self.text.draw(image, "Скорость прокрутки", (x, 504), 11, THEME.text)
        minus_rect = (self.width - 110, 496, self.width - 78, 528)
        plus_rect = (self.width - 52, 496, self.width - 20, 528)
        for action, rect, label in (("SPEED_DOWN", minus_rect, "−"), ("SPEED_UP", plus_rect, "+")):
            rounded_rectangle(image, rect, THEME.surface_hover, 9)
            self.text.draw(image, label, (rect[0] + 10, rect[1] + 4), 16, THEME.text, True)
            self.hit_regions[action] = rect
        self.text.draw(image, str(state.scroll_speed), (self.width - 75, 503), 11, THEME.muted, True)
        zone_rect = (x, 558, self.width - 18, 604)
        rounded_rectangle(image, zone_rect, THEME.surface_hover, 12)
        self.text.draw(image, "Настроить зону распознавания", (x + 12, 572), 10, THEME.text, True)
        self.hit_regions["EDIT_ZONE"] = zone_rect

    def hit_test(self, x: int, y: int) -> str | None:
        for action, (left, top, right, bottom) in self.hit_regions.items():
            if left <= x <= right and top <= y <= bottom:
                return action
        return None
