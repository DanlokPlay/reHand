"""The optional official RTMPose Hand5 model, evaluated on a known hand box."""
from pathlib import Path
from types import SimpleNamespace as NS
import hashlib
import importlib
import sys
import time

import cv2
import numpy as np


MODEL_SHA256 = '39e858936bca0f94c09847d4e70b68a51d6c0adac61f36b457fcadb54621cd29'


class HandRefiner:
    def __init__(self, model_path=None):
        root = Path(getattr(sys, '_MEIPASS', Path(__file__).resolve().parents[2]))
        path = Path(model_path) if model_path else root/'assets/rtmpose_hand5.onnx'
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != MODEL_SHA256:
            raise RuntimeError('Модель RTMPose отсутствует или повреждена')
        try:
            ort = importlib.import_module('onnxruntime')
        except ModuleNotFoundError as error:
            raise RuntimeError('Не установлен ONNX Runtime. Установите зависимости из req.txt') from error
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name

    def predict(self, frame, hand):
        started = time.perf_counter()
        height, width = frame.shape[:2]
        points = np.array([(p.x*width, p.y*height) for p in hand.landmark], dtype=np.float32)
        if points.shape != (21,2) or not np.isfinite(points).all():
            raise ValueError('Некорректная область кисти')
        low, high = points.min(0), points.max(0)
        center = (low+high)/2
        size = max(float(max(high-low))*1.25, 32.)
        affine = np.float32([[256/size,0,128-center[0]*256/size],
                             [0,256/size,128-center[1]*256/size]])
        image = cv2.warpAffine(frame, affine, (256,256))[:,:,::-1].astype(np.float32)
        image = (image-np.array([123.675,116.28,103.53],np.float32))/np.array([58.395,57.12,57.375],np.float32)
        tensor = np.ascontiguousarray(image.transpose(2,0,1)[None])
        sx, sy = self.session.run(None,{self.input_name:tensor})
        if sx.shape != (1,21,512) or sy.shape != (1,21,512) or not np.isfinite(sx).all() or not np.isfinite(sy).all():
            raise ValueError('Некорректный ответ RTMPose')
        xy = (np.stack((sx[0].argmax(-1),sy[0].argmax(-1)),axis=-1)/2-128)*size/256+center
        result = NS(landmark=[NS(x=float(x/width),y=float(y/height),z=0.) for x,y in xy])
        return result, (time.perf_counter()-started)*1000
