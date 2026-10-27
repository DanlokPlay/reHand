"""One source-image crop per inference, with physical-frame coordinates retained."""
from dataclasses import dataclass
import math
from types import SimpleNamespace as NS

import cv2
import numpy as np

from .geometry import visible_palm_support


@dataclass(frozen=True)
class FrameRegion:
    source_width: int
    source_height: int
    left: int
    top: int
    width: int
    height: int

    def restore(self, result):
        # MediaPipe image depth uses the input width, including any padding.
        # World coordinates already use camera axes and metres: leave intact.
        hands = [[NS(x=(self.left+p.x*self.width)/self.source_width,
                     y=(self.top+p.y*self.height)/self.source_height,
                     z=p.z*self.width/self.source_width) for p in hand]
                 for hand in result.hand_landmarks]
        return NS(hand_landmarks=hands, handedness=result.handedness,
                  hand_world_landmarks=getattr(result, 'hand_world_landmarks', ()))


class HandRegionTracker:
    """Worker-owned crop; loss returns to full-image acquisition next frame."""

    MAX_GAP = .18

    def __init__(self, *, stable=False, crop_enabled=True):
        self.stable = bool(stable)
        self.crop_enabled = bool(crop_enabled)
        self.reset()

    def reset(self):
        self.region = self.at = self.size = None
        self.misses = 0

    def prepare(self, frame, at, max_width=640):
        height, width = frame.shape[:2]
        region = self.region
        if (not self.crop_enabled or region is None or self.size != (width, height) or self.at is None
                or not 0 < at-self.at <= self.MAX_GAP):
            self.reset()
            region = FrameRegion(width, height, 0, 0, width, height)
            image = frame
        elif self.stable and self.misses >= 2:
            region = FrameRegion(width, height, 0, 0, width, height)
            image = frame
        else:
            if self.stable and self.misses == 1:
                side = min(2*max(width, height), math.ceil(region.width*1.2))
                region = FrameRegion(width, height,
                    round(region.left+(region.width-side)/2),
                    round(region.top+(region.height-side)/2), side, side)
            x, y, w, h = region.left, region.top, region.width, region.height
            # Constant padding never duplicates fingers at the physical edge.
            image = np.zeros((h, w, 3), dtype=frame.dtype)
            x0, y0, x1, y1 = max(0, x), max(0, y), min(width, x+w), min(height, y+h)
            if x1 > x0 and y1 > y0:
                image[y0-y:y1-y, x0-x:x1-x] = frame[y0:y1, x0:x1]
        if image.shape[1] > max_width:
            scale = max_width/image.shape[1]
            image = cv2.resize(image, (max_width, max(1, round(image.shape[0]*scale))),
                               interpolation=cv2.INTER_AREA)
        return image, region

    def observe(self, result, at, width, height):
        if not self.crop_enabled:
            self.reset()
            return
        if not result.hand_landmarks:
            if self.stable and self.region is not None:
                self.misses += 1
            else:
                self.reset()
            return
        hand = NS(landmark=result.hand_landmarks[0])
        points = hand.landmark
        if (len(points) != 21 or not visible_palm_support(hand)
                or not all(math.isfinite(v) for p in points for v in (p.x, p.y, p.z))):
            self.reset()
            return
        palm = [points[i] for i in (0, 5, 9, 13, 17)]
        span = max(math.hypot((a.x-b.x)*width, (a.y-b.y)*height)
                   for a in palm for b in palm)
        if span < 8:
            self.reset()
            return
        # Palm-based centre does not follow the three free fingertips when
        # they flex. All measured fingers still contribute to the crop bounds.
        wrist, middle = points[0], points[9]
        cx = (wrist.x*.35+middle.x*.65)*width
        cy = (wrist.y*.35+middle.y*.65)*height
        extent = max(max(abs(p.x*width-cx), abs(p.y*height-cy)) for p in points)
        if self.stable:
            extents = sorted(max(abs(p.x*width-cx),abs(p.y*height-cy)) for p in points)
            extent = min(extent,extents[-2]*1.4)
        side = min(2*max(width, height), max(96., 3*span, 2.5*extent))
        if self.region is not None and self.size == (width, height) and self.at is not None:
            dt = at-self.at
            if 0 < dt <= self.MAX_GAP:
                # Expand immediately to avoid cropping a real opening; reduce
                # scale gradually. Position always follows the latest image.
                alpha = 1-math.exp(-dt/.12)
                side = max(side, self.region.width+(side-self.region.width)*alpha)
        side = math.ceil(side)
        self.region = FrameRegion(width, height, round(cx-side/2), round(cy-side/2), side, side)
        self.at, self.size = at, (width, height)
        self.misses = 0
