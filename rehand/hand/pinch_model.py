"""Small local classifier of hand shape; profiles contain numbers, never images."""
from dataclasses import dataclass, replace
from functools import cached_property
import math
from pathlib import Path

import numpy as np

from ..config import HAND_TUNING
from ..storage import write_json
from .gesture_space import spatial_hand
from .gestures import recognize_deep_pinch, recognize_pinch_pressed, recognize_pinch_ready, recognize_pinch_released


# Learn thumb/index shape relative to the palm. Unrelated fingertips must not
# become a shortcut (e.g. "other fingers straight" instead of actual contact).
PAIRS = ((4,8),(4,7),(4,6),(4,5),(3,8),(2,8),(8,5),(8,6))
JOINTS = ((2,3,4),(5,6,8))
FEATURE_COUNT = 2*(len(PAIRS)+4+len(JOINTS))+len(PAIRS)


def features(image, world, aspect=1.0):
    form = spatial_hand(world)
    if form is None:
        return None
    try:
        projected = np.array([(p.x*aspect,p.y,p.z*aspect) for p in image.landmark], dtype=float)
        spatial = np.array([(p.x,p.y,p.z) for p in form.landmark], dtype=float)
        if projected.shape != (21,3) or not np.isfinite(projected).all():
            return None
        values, distances = [], []
        for points in (projected, spatial):
            scale = max(np.linalg.norm(points[0]-points[9]), np.linalg.norm(points[5]-points[17]), .001)
            points = (points-points[0])/scale
            gaps = [float(np.linalg.norm(points[a]-points[b])) for a,b in PAIRS]
            distances.append(gaps)
            values.extend(gaps)
            for a,b in ((4,8),(4,7)):
                delta = points[a]-points[b]
                values.extend((float(np.linalg.norm(delta[:2])), abs(float(delta[2]))))
            for a,b,c in JOINTS:
                first, second = points[a]-points[b], points[c]-points[b]
                values.append(float(np.dot(first,second)/max(1e-8,np.linalg.norm(first)*np.linalg.norm(second))))
        values.extend(min(a,b) for a,b in zip(*distances))
        return tuple(float(np.clip(v,-5,5)) for v in values)
    except (AttributeError, IndexError, TypeError, ValueError):
        return None


@dataclass(frozen=True)
class PinchModel:
    center: tuple[float, ...]
    scale: tuple[float, ...]
    weights: tuple[float, ...]
    bias: float
    accuracy: float = 0.0
    centers: tuple[tuple[float, ...], ...] = ()
    kernel_weights: tuple[float, ...] = ()

    @cached_property
    def _kernel_centers(self):
        value = np.asarray(self.centers,dtype=float)
        value.flags.writeable = False
        return value

    @cached_property
    def _kernel_coefficients(self):
        value = np.asarray(self.kernel_weights,dtype=float)
        value.flags.writeable = False
        return value

    def probability(self, vector):
        if vector is None or len(vector) != FEATURE_COUNT:
            return None
        data = np.asarray(vector, dtype=float)
        if not np.isfinite(data).all():
            return None
        normalized = np.clip((data-self.center)/self.scale,-8,8)
        if self.centers:
            similarity = np.exp(-.3*np.mean((self._kernel_centers-normalized)**2,axis=1))
            if similarity.max()<.15:
                return None
            value = 4*float(similarity@self._kernel_coefficients)
        else:
            value = float(np.dot(normalized,self.weights)+self.bias)
        return 1/(1+math.exp(-max(-40,min(40,value))))

    def to_dict(self):
        result = dict(version=2 if self.centers else 1,center=self.center,scale=self.scale,weights=self.weights,
                      bias=self.bias,accuracy=self.accuracy)
        if self.centers:
            result.update(centers=self.centers,kernel_weights=self.kernel_weights)
        return result

    @classmethod
    def from_dict(cls, data):
        try:
            if not isinstance(data,dict) or data.get('version') not in (1,2):
                return None
            arrays = [tuple(float(v) for v in data[k]) for k in ('center','scale','weights')]
            if any(len(a)!=FEATURE_COUNT or not all(math.isfinite(v) for v in a) for a in arrays):
                return None
            if any(abs(v)>10 for v in arrays[0]) or any(not .02<=v<=20 for v in arrays[1]):
                return None
            bias, accuracy = float(data['bias']), float(data['accuracy'])
            if not math.isfinite(bias) or abs(bias)>40 or not 0<=accuracy<=1 or any(abs(v)>40 for v in arrays[2]):
                return None
            centers, kernel_weights = (), ()
            if data['version']==2:
                centers = tuple(tuple(float(v) for v in row) for row in data['centers'])
                kernel_weights = tuple(float(v) for v in data['kernel_weights'])
                if (not 1<=len(centers)<=400 or len(centers)!=len(kernel_weights)
                    or any(len(row)!=FEATURE_COUNT or any(not math.isfinite(v) or abs(v)>8 for v in row) for row in centers)
                    or any(not math.isfinite(v) or abs(v)>100 for v in kernel_weights)):
                    return None
            return cls(*arrays,bias,accuracy,centers,kernel_weights)
        except (KeyError,TypeError,ValueError,OverflowError):
            return None


def fit(rows, labels):
    x, y = np.asarray(rows,dtype=float), np.asarray(labels,dtype=float)
    if (x.ndim!=2 or x.shape[1]!=FEATURE_COUNT or y.ndim!=1 or len(x)!=len(y)
            or not np.isfinite(x).all() or not np.isin(y,[0,1]).all()):
        raise ValueError('Некорректные примеры щипка')
    if len(x)<40 or any(np.count_nonzero(y==value)<20 for value in (0,1)):
        raise ValueError('Недостаточно примеров раскрытия и сжатия')
    center, scale = x.mean(axis=0), np.maximum(x.std(axis=0),.05)
    x = np.clip((x-center)/scale,-8,8)
    weights, bias = np.zeros(FEATURE_COUNT), 0.0
    importance = np.where(y==1,.5/max(.001,y.mean()),.5/max(.001,1-y.mean()))
    # Balanced logistic regression. Its small fixed feature vector keeps
    # inference cheap; independent repetitions decide whether it is usable.
    for _ in range(500):
        logits = np.clip(x@weights+bias,-30,30)
        error = (1/(1+np.exp(-logits))-y)*importance
        gradient = x.T@error/len(y)+.015*weights
        weights -= .08*gradient
        bias -= .08*error.mean()
    return PinchModel(tuple(center),tuple(scale),tuple(weights),float(bias))


def fit_shapes(blocks):
    """A bounded kernel model represents several camera-dependent hand shapes."""
    rows, labels = [], []
    for index, block in enumerate(blocks):
        selected = np.linspace(0,len(block)-1,min(100,len(block)),dtype=int)
        rows.extend(block[i] for i in selected)
        labels.extend([index%2]*len(selected))
    x,y = np.asarray(rows,dtype=float),np.asarray(labels,dtype=float)
    if x.ndim!=2 or x.shape[1]!=FEATURE_COUNT or not np.isfinite(x).all():
        raise ValueError('Некорректные примеры щипка')
    center,scale = x.mean(axis=0),np.maximum(x.std(axis=0),.05)
    normalized = np.clip((x-center)/scale,-8,8)
    distances = np.mean((normalized[:,None,:]-normalized[None,:,:])**2,axis=2)
    coefficients = np.linalg.solve(np.exp(-.3*distances)+.05*np.eye(len(x)),y*2-1)
    return PinchModel(tuple(center),tuple(scale),(0.,)*FEATURE_COUNT,0.,
                      centers=tuple(tuple(row) for row in normalized),kernel_weights=tuple(coefficients))


@dataclass(frozen=True)
class TrainingResult:
    model: PinchModel | None
    message: str
    sensitivity: float = 0.0
    specificity: float = 0.0


def train_repetitions(blocks):
    """Both poses supply training and a separate contiguous held-out tail."""
    if len(blocks)!=4 or any(len(block)<25 for block in blocks):
        return TrainingResult(None,'Мало данных. Держите руку в кадре во время записи.')
    try:
        splits = [max(17,int(len(block)*.7)) for block in blocks]
        model = fit_shapes([block[:split] for block,split in zip(blocks,splits)])
        opened, closed = [], []
        for index,(block,split) in enumerate(zip(blocks,splits)):
            scores = [model.probability(row) for row in block[split:]]
            passed = sum(p is not None and (p>=.85 if index%2 else p<=.15) for p in scores)/len(scores)
            (closed if index%2 else opened).append(passed)
        sensitivity,specificity = min(closed),min(opened)
        if sensitivity<.90 or specificity<.98:
            return TrainingResult(None,f'Касание распознано: {sensitivity:.0%}. Раскрытие распознано: {specificity:.0%}. '
                                  'Положения различаются неуверенно. Предыдущая настройка сохранена.',
                                  sensitivity,specificity)
        # Keep this exact tested model. The held-out rows never become centers.
        model = replace(model,accuracy=min(sensitivity,specificity))
        return TrainingResult(model,'Щипок настроен. Отдельные проверочные примеры распознаны уверенно.',sensitivity,specificity)
    except (ValueError,TypeError,FloatingPointError,np.linalg.LinAlgError):
        return TrainingResult(None,'Не удалось обучить щипок. Предыдущая настройка сохранена.')


def apply_prediction(observation, probability, *, already_pressed=False, dragging=False, drag_release=30, required=False):
    if probability is None and required:
        return replace(observation,pinch_available=False,pinch_ready=False,pinch_pressed=False,
                       pinch_contact=False,pinch_deep=False,pinch_released=False)
    if probability is None or not observation.pinch_available:
        return observation
    close = .2*HAND_TUNING.pinch_close_scale
    measurement = (close*(2-1.65*probability),close,.2*HAND_TUNING.pinch_open_scale,0.0)
    return replace(observation,
        pinch_ready=recognize_pinch_ready(None,measurement=measurement),
        pinch_pressed=recognize_pinch_pressed(None,already_pressed,dragging,drag_release=drag_release,measurement=measurement),
        pinch_contact=recognize_pinch_pressed(None,measurement=measurement),
        pinch_deep=recognize_deep_pinch(None,measurement=measurement),
        pinch_released=recognize_pinch_released(None,already_pressed=already_pressed,dragging=dragging,
                                              drag_release=drag_release,measurement=measurement))


class ProfileStore:
    def __init__(self,path):
        self.path = Path(path)
        try:
            import json
            value = json.loads(self.path.read_text(encoding='utf-8'))
            self.models = {k:m for k,v in value.items() if isinstance(k,str) and (m:=PinchModel.from_dict(v)) is not None} if isinstance(value,dict) else {}
        except (OSError,ValueError,TypeError):
            self.models = {}

    def save(self):
        snapshot = self.models.copy()
        write_json(self.path,{key:model.to_dict() for key,model in snapshot.items()})
