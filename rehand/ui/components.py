from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:  # pragma: no cover - runtime fallback
    Image = ImageDraw = ImageFont = None


def rounded_rectangle(image, rect, color, radius=14, thickness=-1) -> None:
    x1, y1, x2, y2 = map(int, rect)
    radius = max(0, min(int(radius), (x2 - x1) // 2, (y2 - y1) // 2))
    if radius == 0:
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
        return
    if thickness < 0:
        cv2.rectangle(image, (x1 + radius, y1), (x2 - radius, y2), color, -1)
        cv2.rectangle(image, (x1, y1 + radius), (x2, y2 - radius), color, -1)
        for center in (
            (x1 + radius, y1 + radius),
            (x2 - radius, y1 + radius),
            (x1 + radius, y2 - radius),
            (x2 - radius, y2 - radius),
        ):
            cv2.circle(image, center, radius, color, -1, cv2.LINE_AA)
        return
    cv2.line(image, (x1 + radius, y1), (x2 - radius, y1), color, thickness, cv2.LINE_AA)
    cv2.line(image, (x1 + radius, y2), (x2 - radius, y2), color, thickness, cv2.LINE_AA)
    cv2.line(image, (x1, y1 + radius), (x1, y2 - radius), color, thickness, cv2.LINE_AA)
    cv2.line(image, (x2, y1 + radius), (x2, y2 - radius), color, thickness, cv2.LINE_AA)
    cv2.ellipse(image, (x1 + radius, y1 + radius), (radius, radius), 0, 180, 270, color, thickness, cv2.LINE_AA)
    cv2.ellipse(image, (x2 - radius, y1 + radius), (radius, radius), 0, 270, 360, color, thickness, cv2.LINE_AA)
    cv2.ellipse(image, (x1 + radius, y2 - radius), (radius, radius), 0, 90, 180, color, thickness, cv2.LINE_AA)
    cv2.ellipse(image, (x2 - radius, y2 - radius), (radius, radius), 0, 0, 90, color, thickness, cv2.LINE_AA)


def translucent_panel(image, rect, color, alpha=0.82, radius=14, border=None) -> None:
    x1, y1, x2, y2 = map(int, rect)
    image_height, image_width = image.shape[:2]
    clipped_x1, clipped_y1 = max(0, x1), max(0, y1)
    clipped_x2, clipped_y2 = min(image_width - 1, x2), min(image_height - 1, y2)
    if clipped_x1 > clipped_x2 or clipped_y1 > clipped_y2:
        return
    target = image[clipped_y1 : clipped_y2 + 1, clipped_x1 : clipped_x2 + 1]
    overlay = target.copy()
    local_rect = (
        x1 - clipped_x1,
        y1 - clipped_y1,
        x2 - clipped_x1,
        y2 - clipped_y1,
    )
    rounded_rectangle(overlay, local_rect, color, radius, -1)
    cv2.addWeighted(overlay, alpha, target, 1.0 - alpha, 0, target)
    if border is not None:
        rounded_rectangle(image, rect, border, radius, 1)


def cover_resize(frame, width: int, height: int):
    source_height, source_width = frame.shape[:2]
    scale = max(width / max(1, source_width), height / max(1, source_height))
    resized_width = max(width, int(round(source_width * scale)))
    resized_height = max(height, int(round(source_height * scale)))
    resized = cv2.resize(frame, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
    x = (resized_width - width) // 2
    y = (resized_height - height) // 2
    return resized[y : y + height, x : x + width]


class UnicodeTextRenderer:
    def __init__(self, cache_size: int = 256) -> None:
        self.cache_size = cache_size
        self._cache: OrderedDict[tuple, np.ndarray] = OrderedDict()
        self._font_paths = {
            False: self._find_font(("segoeui.ttf", "arial.ttf")),
            True: self._find_font(("seguisb.ttf", "segoeuib.ttf", "arialbd.ttf")),
        }

    @staticmethod
    def _find_font(names) -> str | None:
        for root in (Path("C:/Windows/Fonts"), Path.cwd() / "assets"):
            for name in names:
                candidate = root / name
                if candidate.exists():
                    return str(candidate)
        return None

    def _render(self, text: str, size: int, color, bold: bool) -> np.ndarray | None:
        if Image is None or not self._font_paths[bold]:
            return None
        key = (text, size, tuple(color), bold)
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            return cached
        font = ImageFont.truetype(self._font_paths[bold], size)
        left, top, right, bottom = font.getbbox(text)
        width, height = max(1, right - left + 4), max(1, bottom - top + 4)
        layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(layer)
        b, g, r = color
        draw.text((2 - left, 2 - top), text, font=font, fill=(r, g, b, 255))
        rgba = np.asarray(layer)
        bgra = rgba[:, :, [2, 1, 0, 3]].copy()
        self._cache[key] = bgra
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return bgra

    def draw(self, image, text: str, position, size=16, color=(255, 255, 255), bold=False):
        x, y = map(int, position)
        layer = self._render(str(text), int(size), color, bold)
        if layer is None:
            cv2.putText(
                image,
                str(text).encode("ascii", "replace").decode("ascii"),
                (x, y + size),
                cv2.FONT_HERSHEY_SIMPLEX,
                size / 28.0,
                color,
                1,
                cv2.LINE_AA,
            )
            return
        height, width = layer.shape[:2]
        image_height, image_width = image.shape[:2]
        if x >= image_width or y >= image_height or x + width <= 0 or y + height <= 0:
            return
        source_x1, source_y1 = max(0, -x), max(0, -y)
        target_x1, target_y1 = max(0, x), max(0, y)
        target_x2, target_y2 = min(image_width, x + width), min(image_height, y + height)
        source = layer[
            source_y1 : source_y1 + target_y2 - target_y1,
            source_x1 : source_x1 + target_x2 - target_x1,
        ]
        alpha = source[:, :, 3:4].astype(np.float32) / 255.0
        target = image[target_y1:target_y2, target_x1:target_x2]
        target[:] = (source[:, :, :3] * alpha + target * (1.0 - alpha)).astype(np.uint8)


def draw_progress_ring(image, center, radius, progress, color, background, thickness=4):
    cv2.circle(image, center, radius, background, thickness, cv2.LINE_AA)
    if progress > 0:
        cv2.ellipse(
            image,
            center,
            (radius, radius),
            -90,
            0,
            max(1.0, min(1.0, progress)) * 360.0,
            color,
            thickness,
            cv2.LINE_AA,
        )
