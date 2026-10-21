"""Bounded, time-smoothed shadow correction without changing frame geometry."""
from __future__ import annotations

import math

import cv2
import numpy as np


class LowLightBrightener:
    MAX_GAMMA = 2.2
    TARGET_LUMA = .36
    RESPONSE_SECONDS = .35

    def __init__(self):
        self.gamma = 1.0
        self._last_at = None
        self._lut_gamma = None
        self._lut = None

    def apply(self, frame, timestamp):
        height, width = frame.shape[:2]
        sample = frame[::max(1,height//90), ::max(1,width//160)]
        luma = float(cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY).mean()) / 255
        target = max(1.0, min(self.MAX_GAMMA,
                            math.log(max(luma,1/255))/math.log(self.TARGET_LUMA)))
        if self._last_at is None:
            self.gamma = target
        else:
            elapsed = max(0.0, timestamp-self._last_at)
            alpha = -math.expm1(-elapsed/self.RESPONSE_SECONDS)
            self.gamma += alpha*(target-self.gamma)
        self._last_at = timestamp
        gamma = round(self.gamma, 2)
        if gamma <= 1.0:
            return frame
        if gamma != self._lut_gamma:
            self._lut = np.clip(np.round(255*(np.arange(256)/255)**(1/gamma)),0,255).astype(np.uint8)
            self._lut_gamma = gamma
        return cv2.LUT(frame, self._lut)
