"""Opt-in contact measurement from the image, without inferred finger depth.

This cannot distinguish touching tips from tips overlapping at different depths.
Opening must create a visible gap. Keep the spatial mode as the normal default.
"""
import math


def visible_contact_measurement(image, aspect):
    try:
        points = [(float(p.x)*aspect, float(p.y)) for p in image.landmark]
        if len(points) != 21 or not all(math.isfinite(v) for p in points for v in p):
            return None
        scale = max(math.dist(points[0], points[9]), math.dist(points[5], points[17]))
        if scale <= 1e-6:
            return None
        # Distances are in palm units. No absolute minimum may turn a tiny hand
        # into a contact. Existing press/release ratios and drag slider apply.
        return math.dist(points[4], points[8])/scale, .28, .68, 0.0
    except (AttributeError, TypeError, ValueError, OverflowError):
        return None
