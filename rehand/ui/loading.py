from __future__ import annotations

import math
import time

import cv2
import numpy as np

from ..state import CameraStatus, StartupStage
from .components import UnicodeTextRenderer, rounded_rectangle, translucent_panel
from .theme import THEME


class LoadingRenderer:
    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.text = UnicodeTextRenderer()
        self.hit_regions: dict[str, tuple[int, int, int, int]] = {}

    def draw(self, status: CameraStatus, models_ready: bool = False, now: float | None = None):
        now = time.monotonic() if now is None else now
        canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        for row in range(self.height):
            blend = row / max(1, self.height - 1)
            canvas[row, :] = (
                int(THEME.background[0] + 24 * blend),
                int(THEME.background[1] + 12 * blend),
                int(THEME.background[2] + 8 * blend),
            )
        glow = canvas.copy()
        cv2.circle(glow, (self.width // 2, self.height // 2 - 40), 280, THEME.accent, -1, cv2.LINE_AA)
        cv2.addWeighted(glow, 0.22, canvas, 0.78, 0, canvas)

        card_width, card_height = 520, 350
        left = (self.width - card_width) // 2
        top = (self.height - card_height) // 2
        translucent_panel(
            canvas,
            (left, top, left + card_width, top + card_height),
            THEME.panel,
            0.94,
            24,
            THEME.border,
        )
        rounded_rectangle(canvas, (left + 32, top + 30, left + 84, top + 82), THEME.accent, 16)
        self.text.draw(canvas, "R", (left + 49, top + 42), 24, THEME.background, True)
        self.text.draw(canvas, "reHand", (left + 102, top + 36), 25, THEME.text, True)
        self.text.draw(canvas, "Управление компьютером без касаний", (left + 102, top + 66), 13, THEME.muted)

        if status.error:
            self.text.draw(canvas, "Не удалось запустить камеру", (left + 32, top + 118), 20, THEME.danger, True)
            self.text.draw(canvas, status.error, (left + 32, top + 154), 14, THEME.muted)
            retry_rect = (left + 32, top + 248, left + 250, top + 302)
            exit_rect = (left + 270, top + 248, left + 488, top + 302)
            rounded_rectangle(canvas, retry_rect, THEME.accent, 14)
            rounded_rectangle(canvas, exit_rect, THEME.surface, 14)
            self.text.draw(canvas, "Повторить", (retry_rect[0] + 65, retry_rect[1] + 16), 15, THEME.background, True)
            self.text.draw(canvas, "Выйти", (exit_rect[0] + 82, exit_rect[1] + 16), 15, THEME.text, True)
            self.hit_regions = {"RETRY": retry_rect, "EXIT": exit_rect}
            return canvas

        stage = status.stage
        if status.ready and not models_ready:
            stage = StartupStage.MODELS
        elif status.ready and models_ready:
            stage = StartupStage.READY
        self.text.draw(canvas, stage.value, (left + 32, top + 118), 20, THEME.text, True)
        self.text.draw(
            canvas,
            (
                f"Проверяем: {status.device_name[:42]}"
                if status.device_name
                else "Автоматически подбираем доступную камеру"
            ),
            (left + 32, top + 151),
            13,
            THEME.muted,
        )

        center = (left + card_width // 2, top + 222)
        for index in range(3):
            radius = 34 + index * 11
            start = (now * (120 - index * 24) + index * 90) % 360
            color = THEME.accent if index == 0 else THEME.accent_blue
            cv2.ellipse(canvas, center, (radius, radius), 0, start, start + 86, color, 3, cv2.LINE_AA)
        pulse = 0.5 + 0.5 * math.sin(now * 3.2)
        cv2.circle(canvas, center, int(8 + 3 * pulse), THEME.accent, -1, cv2.LINE_AA)

        stages = (
            StartupStage.CAMERA,
            StartupStage.FIRST_FRAME,
            StartupStage.RESOLUTION,
            StartupStage.MODELS,
            StartupStage.READY,
        )
        stage_index = stages.index(stage) if stage in stages else -1
        line_y = top + 316
        for index, item in enumerate(stages):
            x = left + 44 + index * 103
            completed = index < stage_index or stage == StartupStage.READY
            current = index == stage_index
            color = THEME.success if completed else THEME.accent if current else THEME.border
            cv2.circle(canvas, (x, line_y), 5, color, -1, cv2.LINE_AA)
            if index < len(stages) - 1:
                cv2.line(canvas, (x + 7, line_y), (x + 94, line_y), THEME.border, 2, cv2.LINE_AA)
        self.hit_regions = {}
        return canvas

    def hit_test(self, x: int, y: int) -> str | None:
        for action, (left, top, right, bottom) in self.hit_regions.items():
            if left <= x <= right and top <= y <= bottom:
                return action
        return None
