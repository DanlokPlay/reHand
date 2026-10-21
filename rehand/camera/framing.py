"""A camera region uses normalized full-frame coordinates before mirroring."""
import math

FULL_FRAME = (0.0, 0.0, 1.0, 1.0)


def validated_region(value):
    if not isinstance(value, (tuple, list)) or len(value) != 4:
        return FULL_FRAME
    if any(type(v) not in (float, int) or not math.isfinite(v) for v in value):
        return FULL_FRAME
    left, top, right, bottom = map(float, value)
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1
            and right-left >= .1-1e-9 and bottom-top >= .1-1e-9):
        return FULL_FRAME
    return left, top, right, bottom


def crop_frame(image, region):
    left, top, right, bottom = validated_region(region)
    height, width = image.shape[:2]
    x0, y0 = round(left*width), round(top*height)
    x1, y1 = max(x0+1, round(right*width)), max(y0+1, round(bottom*height))
    return image[y0:y1, x0:x1]
