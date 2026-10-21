"""Use one isotropic, palm-scaled space for the shape of a gesture."""
import math
from types import SimpleNamespace


def spatial_hand(world_landmarks):
    try:
        points = world_landmarks.landmark
        xyz = tuple(tuple(float(getattr(p, axis)) for axis in ('x', 'y', 'z')) for p in points)
        if len(xyz) != 21 or not all(math.isfinite(v) for p in xyz for v in p):
            return None
        length = max(math.dist(xyz[0], xyz[9]), math.dist(xyz[5], xyz[17]))
        if not .005 <= length <= .5:
            return None
        a = tuple(x-y for x, y in zip(xyz[5], xyz[0]))
        b = tuple(x-y for x, y in zip(xyz[17], xyz[0]))
        cross = (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
        if math.sqrt(sum(v*v for v in cross)) < .025*length*length:
            return None
        factor = .2/length
        return SimpleNamespace(spatial=True, landmark=[SimpleNamespace(**dict(zip(
            ('x', 'y', 'z'), ((v-origin)*factor for v, origin in zip(p, xyz[0]))))) for p in xyz])
    except (AttributeError, TypeError, ValueError, OverflowError):
        return None
