"""Geometry shared by isolated research-model comparisons, never mouse input."""
import cv2
import numpy as np

from .experiment_data import box_from_prediction, transform_xy


def square_crop(image, row, size, *, rgb=False, mirror=False):
    center, side = box_from_prediction(row)
    if size < 2 or not np.isfinite(side) or side <= 0:
        raise ValueError('Invalid model crop')
    matrix = np.array([[size/side, 0, size/2-center[0]*size/side],
                       [0, size/side, size/2-center[1]*size/side]], np.float64)
    if mirror:
        matrix[0] *= -1
        matrix[0, 2] += size-1
    crop = cv2.warpAffine(image, matrix, (size, size))
    if rgb:
        crop = crop[:, :, ::-1]
    return np.ascontiguousarray(crop), cv2.invertAffineTransform(matrix)


def restore_uv(uv, inverse, size):
    uv = np.asarray(uv, dtype=np.float64).reshape(21, 2)
    if not np.isfinite(uv).all():
        raise ValueError('Nonfinite predicted joints')
    return transform_xy(uv*size, inverse)


def label_identity(row):
    return row['source_video_sha256'], int(row['video_index'])


def restore_centered_uv(uv,center,side,*,mirror=False):
    """Official HaMeR/Hamba normalized perspective output, before the +.5."""
    uv=np.asarray(uv,dtype=np.float64).reshape(21,2).copy()
    if not np.isfinite(uv).all() or not np.isfinite(side) or side<=0:
        raise ValueError('Invalid projected model joints')
    if mirror:uv[:,0]*=-1
    return uv*side+np.asarray(center,dtype=np.float64)


def temporal_window(index,available,*,length=9,gap=10,lookahead=True):
    """Centered author window, or the explicit future-clamped research variant."""
    if available<1 or not 0<=index<available or length<1 or length%2!=1 or gap<1:
        raise ValueError('Invalid temporal window')
    indices=np.arange(-(length//2),length//2+1)*gap+index
    if not lookahead:indices=np.minimum(indices,index)
    return np.clip(indices,0,available-1).astype(int)
