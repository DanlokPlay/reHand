"""Store predictions as drafts; export only explicitly reviewed annotations."""
from datetime import datetime,timezone
import hashlib
import json
import math
from pathlib import Path
import uuid

import cv2
import numpy as np

JOINTS = ['Запястье']+[f'{finger} {j}' for finger in ['Большой','Указательный','Средний','Безымянный','Мизинец'] for j in range(1,5)]
PHASES = (
    'Раскройте пальцы. Ладонь к камере.',
    'Соедините большой и указательный. Остальные пальцы можно согнуть.',
    'Раскройте пальцы. Медленно поверните ладонь правым боком.',
    'Удерживайте касание при боковом повороте.',
    'Раскройте пальцы. Поверните ладонь в другую сторону.',
    'Соединяйте и раскрывайте пальцы, слегка меняя поворот.',
)


def save_json(path,data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
    temporary.replace(path)


class DatasetSession:
    def __init__(self,root,role,*,folder=None):
        if role not in ('train','val','test'): raise ValueError('Некорректная часть выборки')
        self.folder = Path(folder) if folder else Path(root)/'sessions'/(
            datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:6])
        self.folder.mkdir(parents=True,exist_ok=True)
        (self.folder/'images').mkdir(exist_ok=True)
        self.data = dict(format=1,session_id=self.folder.name,role=role,frames=[],
                         prediction_is_ground_truth=False,dropped_samples=0)
        self.save()

    @classmethod
    def load(cls,folder):
        obj = object.__new__(cls)
        obj.folder = Path(folder)
        obj.data = json.loads((obj.folder/'session.json').read_text('utf8'))
        if obj.data.get('format')!=1: raise ValueError('Неподдерживаемый формат записи')
        return obj

    def save(self):
        save_json(self.folder/'session.json',self.data)

    def add(self,frame,at,sequence,phase,points=None,*,provider='none',crop_rect=None):
        if not math.isfinite(at): raise ValueError('Некорректное время кадра')
        if self.data['frames'] and at<=self.data['frames'][-1]['source_timestamp']:
            raise ValueError('Время кадра должно возрастать')
        h,w = frame.shape[:2]
        xy = np.array(points,np.float64,copy=True) if points is not None else None
        if xy is not None and (xy.shape!=(21,2) or not np.isfinite(xy).all()):
            raise ValueError('Некорректные подсказки точек')
        left,top,right,bottom = 0,0,w,h
        if crop_rect is not None:
            if len(crop_rect)!=4 or not all(isinstance(v,(int,np.integer)) for v in crop_rect):
                raise ValueError('Некорректная область кадрирования')
            left,top,right,bottom=map(int,crop_rect)
            if not (0<=left<right<=w and 0<=top<bottom<=h):raise ValueError('Область вне изображения')
        elif xy is not None:
            low,high = xy.min(0),xy.max(0)
            size = max(float(max(high-low))*1.5,64.)
            center = (low+high)/2
            left,top = max(0,int(center[0]-size/2)),max(0,int(center[1]-size/2))
            right,bottom = min(w,int(center[0]+size/2)+1),min(h,int(center[1]+size/2)+1)
            if right-left<16 or bottom-top<16: left,top,right,bottom=0,0,w,h
        image = frame[top:bottom,left:right]
        name = f'{len(self.data["frames"]):05d}.jpg'
        ok,encoded = cv2.imencode('.jpg',image,[cv2.IMWRITE_JPEG_QUALITY,92])
        if not ok: raise RuntimeError('Не удалось сохранить изображение')
        payload = encoded.tobytes()
        (self.folder/'images'/name).write_bytes(payload)
        if xy is None:
            keypoints = [[0.,0.,0] for _ in range(21)]
        else:
            xy -= [left,top]
            keypoints = [[float(x),float(y),2 if 0<=x<image.shape[1] and 0<=y<image.shape[0] else 0] for x,y in xy]
        row = dict(image='images/'+name,width=image.shape[1],height=image.shape[0],
                   source_timestamp=float(at),source_sequence=int(sequence),
                   source_size=[w,h],crop_rect=[left,top,right,bottom],
                   phase_hint=str(phase),provider=provider,sha256=hashlib.sha256(payload).hexdigest(),
                   keypoints=keypoints,reviewed=False,contact=None,no_hand=False)
        self.data['frames'].append(row)
        self.save()
        return row

    def review(self,index,keypoints,contact,*,no_hand=False):
        if no_hand and contact is None:contact='uncertain'
        if contact not in ('open','closed','uncertain'): raise ValueError('Отметьте касание или раскрытие')
        points = np.array(keypoints,np.float64,copy=True)
        row = self.data['frames'][index]
        if points.shape!=(21,3) or not np.isfinite(points).all(): raise ValueError('Нужно 21 корректное значение')
        if any(v not in (0,2) for v in points[:,2]): raise ValueError('Невидимые точки нужно скрыть')
        for x,y,v in points:
            if v and not (0<=x<row['width'] and 0<=y<row['height']): raise ValueError('Видимая точка вне изображения')
        if not no_hand and np.count_nonzero(points[:,2])<3: raise ValueError('Отметьте минимум три видимых сустава или «Руки нет»')
        if no_hand: points[:,2]=0
        row.update(keypoints=points.tolist(),contact=contact,no_hand=bool(no_hand),reviewed=True)
        self.save()


def export_verified(root):
    root = Path(root)
    sessions = [DatasetSession.load(path.parent) for path in sorted((root/'sessions').glob('*/session.json'))]
    output = {role:dict(images=[],annotations=[],categories=[dict(id=1,name='hand',keypoints=JOINTS,skeleton=[])])
              for role in ('train','val','test')}
    counts = {role:0 for role in output}
    seen = {}
    video_splits = {}
    audit = []
    image_id = 0
    for session in sessions:
        role = session.data['role']
        if role not in output: raise ValueError('Некорректная часть выборки')
        for row in session.data['frames']:
            if not row.get('reviewed'): continue
            video_id=row.get('source_video_sha256')
            if video_id:
                if video_id in video_splits and video_splits[video_id]!=role:
                    raise ValueError('Кадры одного видео попали в разные части выборки')
                video_splits[video_id]=role
            if row.get('contact') not in ('open','closed','uncertain'): raise ValueError('Неполная проверенная разметка')
            image_id += 1
            filename = (session.folder/row['image']).resolve()
            if not filename.is_relative_to(root.resolve()): raise ValueError('Изображение за пределами набора')
            digest = hashlib.sha256(filename.read_bytes()).hexdigest()
            if digest!=row['sha256']: raise ValueError('Изображение изменено после разметки')
            if digest in seen and seen[digest]!=role: raise ValueError('Одинаковое изображение попало в разные части выборки')
            seen[digest] = role
            audit.append(dict(session_id=session.folder.name,image=row['image'],role=role,contact=row['contact'],no_hand=row['no_hand']))
            if row['no_hand']: continue  # retained for pipeline evaluation, not top-down pose training
            points = np.asarray(row['keypoints'],np.float64)
            if points.shape!=(21,3) or not np.isfinite(points).all(): raise ValueError('Повреждённая разметка')
            visible = points[:,2]==2
            if visible.sum()<3 or np.any((points[:,2]!=0)&~visible): raise ValueError('Неверная видимость')
            if np.any(points[visible,:2]<0) or np.any(points[visible,:2]>=[row['width'],row['height']]): raise ValueError('Точка вне изображения')
            low,high = points[visible,:2].min(0),points[visible,:2].max(0)
            bbox = [float(low[0]),float(low[1]),max(1.,float(high[0]-low[0])),max(1.,float(high[1]-low[1]))]
            clean = points.copy(); clean[~visible]=0
            output[role]['images'].append(dict(id=image_id,file_name=filename.relative_to(root.resolve()).as_posix(),width=row['width'],height=row['height']))
            output[role]['annotations'].append(dict(id=image_id,image_id=image_id,category_id=1,
                keypoints=clean.flatten().tolist(),num_keypoints=int(visible.sum()),bbox=bbox,area=bbox[2]*bbox[3],iscrowd=0))
            counts[role] += 1
    if any(n==0 for n in counts.values()): raise ValueError('Нужны проверенные кадры трёх отдельных серий: обучение, проверка и тест')
    destination = root/'export'
    destination.mkdir(exist_ok=True)
    for role,data in output.items(): save_json(destination/f'{role}.json',data)
    manifest = dict(format=1,counts=counts,split_by_session=True,reviewed_only=True,
                    contact_labels_are_not_pose_ground_truth=True,frames=audit)
    save_json(destination/'manifest.json',manifest)
    return counts
