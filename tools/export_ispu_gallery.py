"""Export saved comparisons for ISPU; never run inference or change predictions."""
import hashlib
import argparse
import json
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rehand.training.experiment_data import load_labels,transform_xy
from rehand.training.model_comparison import square_crop,label_identity

LAB=Path('D:/_reHand-lab')
MODELS=LAB/'hand-model-comparison'
SITE=Path('D:/Sites/danlokplay.top/ispu')
OUT=SITE/'assets/gallery'
PREFIX='/ispu/assets/gallery/'
PROVENANCE={}


def read(path):
    path=Path(path)
    PROVENANCE[str(path.relative_to(LAB)).replace('\\','/')]=hashlib.sha256(path.read_bytes()).hexdigest()
    return json.loads(path.read_text('utf8'))


def save_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,separators=(',',':'))+'\n','utf8')


def copy(source,relative):
    target=OUT/relative;target.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(source,target)
    return PREFIX+relative


def photo(image,relative):
    target=OUT/relative;target.parent.mkdir(parents=True,exist_ok=True)
    image.save(target,format='WEBP',quality=92,method=4)
    return PREFIX+relative


def prediction(xy,matrix=None,scale=None):
    if xy is None:return {'missing':'Скелет не получен'}
    points=np.asarray(xy,dtype=float)
    if points.shape!=(21,2) or not np.isfinite(points).all():
        return {'missing':'Скелет не получен'}
    if matrix is not None:points=transform_xy(points,matrix)
    if scale is not None:points=points*np.asarray(scale)
    return {'points':np.round(points,3).tolist()}


def model(id,name,note=''):
    return dict(id=id,name=name,note=note)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume',action='store_true',help='Resume an incomplete export only')
    args=parser.parse_args()
    if OUT.exists() and (not args.resume or (OUT/'index.json').exists()):
        raise ValueError('Refusing to overwrite an existing complete gallery')
    OUT.mkdir(parents=True,exist_ok=True)
    main_rows=read(MODELS/'review-three/frames.json')
    mp_rows=read(MODELS/'review-hamer/frames.json')
    assert [(r['camera'],r['index']) for r in main_rows]==[(r['camera'],r['index']) for r in mp_rows]
    frames=[]
    for row,mp in zip(main_rows,mp_rows):
        name=f'main/{row["camera"]}-{row["index"]}'
        # Both review exports must show the same unannotated crop.
        with Image.open(MODELS/'review-three'/row['images'][0]) as a,Image.open(MODELS/'review-hamer'/mp['images'][0]) as b:
            assert a.size==b.size
            assert np.abs(np.asarray(a,dtype=float)-np.asarray(b,dtype=float)).mean()<1
        source=copy(MODELS/'review-three'/row['images'][0],name+'/source.jpg')
        results={}
        for key,index in [('hamer',1),('anyhand',2),('omni',3)]:
            results[key]={'image':copy(MODELS/'review-three'/row['images'][index],name+'/'+key+'.jpg')}
        results['mp']={'image':copy(MODELS/'review-hamer'/mp['images'][1],name+'/mp.jpg')} if mp['paired'] else {'missing':'Нет сохранённой пары MediaPipe'}
        frames.append(dict(camera=row['camera'],index=row['index'],source=source,results=results))
    primary=dict(id='main',title='Основные модели · 115 кадров',
        cameras=[dict(id='webcam',name='Веб-камера'),dict(id='phone',name='Телефон')],
        models=[model('mp','MediaPipe','Полный кадр 640, сохранённый повторный прогон.'),model('hamer','HaMeR'),
                model('anyhand','HaMeR + AnyHand'),model('omni','OmniHands','Покадровый вариант из стенда.')],
        defaults=['mp','hamer'],frames=frames,
        note='Те же 115 кадров, которые использовались в локальном стенде. Предсказания сохранены без сглаживания.')
    save_json(OUT/'main.json',primary)
    print('Primary review exported:',len(frames),flush=True)

    labels_path=LAB/'rtmpose-finetune/assistant-data/assistant-labels.json'
    read(labels_path)
    labels=load_labels(labels_path)
    predictions={}
    for name in ['hamer-v2','anyhand-v1','omni-image-v1','mobrecon-v1','simplehand-v1','hawor-trailing-v1']:
        predictions[name]={label_identity(r):r for r in read(MODELS/'evaluation'/name/'predictions.json')}
    frames=[]
    for row in labels:
        key=label_identity(row);raw=cv2.imread(row['cache_image'])
        if raw is None:raise ValueError('Missing source frame')
        crop,inverse=square_crop(raw,row,420,rgb=True)
        matrix=cv2.invertAffineTransform(inverse)
        source=photo(Image.fromarray(crop),f'additional/{row["camera"]}-{row["video_index"]}.webp')
        seed=next((p['xy'] for p in row['annotation']['proposals'] if p['provider']=='MP forward'),None)
        results={'mp_seed':prediction(seed,matrix)}
        for name,id in [('hamer-v2','hamer'),('anyhand-v1','anyhand'),('omni-image-v1','omni'),
                        ('mobrecon-v1','mobrecon'),('simplehand-v1','simplehand'),('hawor-trailing-v1','hawor')]:
            results[id]=prediction(predictions[name][key]['xy'],matrix)
        frames.append(dict(camera=row['camera'],index=row['video_index'],source=source,results=results))
    additional=dict(id='additional',title='Другие модели · 97 кадров',cameras=primary['cameras'],
        models=[model('mp_seed','MediaPipe · исходная подсказка','Точки MP forward из записи; это другой прогон, чем в основном наборе.'),
                model('hamer','HaMeR'),model('anyhand','HaMeR + AnyHand'),model('omni','OmniHands'),
                model('mobrecon','MobRecon','Официальные backbone и 2D-голова; mesh-декодер не оценивался.'),
                model('simplehand','simpleHand','Сохранённый 2D-выход полной сети.'),
                model('hawor','HaWoR','Проверенный вариант с прошлым контекстом, без будущих кадров.')],
        defaults=['mp_seed','mobrecon'],frames=frames,
        note='Поднабор из 97 кадров тех же записей. Область кадра одинакова для всех моделей. Нарисованы сохранённые предсказания, без ручных исправлений точек.')
    save_json(OUT/'additional.json',additional)
    print('Additional predictions exported:',len(frames),flush=True)

    occ=read(LAB/'handoccnet/evaluation/predictions.json')
    h2o={(r['recording'],r['image']):r for r in read(LAB/'h2onet/evaluation/predictions.json')}
    recordings=sorted({r['recording'] for r in occ})
    frames=[]
    for row in occ:
        key=(row['recording'],row['image']);other=h2o[key]
        assert row['source_image']==other['source_image']
        camera='recording-'+str(recordings.index(row['recording'])+1)
        index=int(Path(row['image']).stem)
        with Image.open(row['source_image']) as original:
            image=original.convert('RGB');size=image.size
            image.thumbnail((512,512))
            scale=(image.width/size[0],image.height/size[1])
            source=photo(image,f'early/{camera}-{index}.webp')
        results={'mp_recorded':prediction(row['recorded_mp'],scale=scale)}
        for id,output in [('mp_replay',row['mediapipe']),('rtmpose',row['rtmpose']),
                          ('handoccnet',row['handoccnet']),('h2onet',other['h2onet'])]:
            results[id]=prediction(output['xy'],scale=scale)
        frames.append(dict(camera=camera,index=index,source=source,results=results))
    early=dict(id='early',title='Ранние эксперименты · 512 кадров',
        cameras=[dict(id='recording-1',name='Запись 1'),dict(id='recording-2',name='Запись 2')],
        models=[model('mp_recorded','MediaPipe · из записи','Точки, сохранённые при записи.'),
                model('mp_replay','MediaPipe · повтор','IMAGE-режим на сохранённой области; не скорость живого трекинга.'),
                model('rtmpose','RTMPose'),model('handoccnet','HandOccNet'),
                model('h2onet','H2ONet','2D-голова текущего кадра; диагностическая 3D-проекция здесь не показана.')],
        defaults=['mp_recorded','handoccnet'],frames=frames,
        note='Две более ранние записи. Это другой набор: результаты нельзя смешивать с основными 115 кадрами. Варианты с зеркалом не выбирались по качеству кадра.')
    save_json(OUT/'early.json',early)
    print('Early experiments exported:',len(frames),flush=True)
    teaser=next(r for r in primary['frames'] if r['camera']=='webcam' and r['index']==531)
    save_json(OUT/'index.json',dict(datasets=[dict(id=d['id'],title=d['title'],url=PREFIX+d['id']+'.json',frames=len(d['frames'])) for d in [primary,additional,early]],teaser=teaser))
    save_json(OUT/'provenance.json',dict(source_sha256=PROVENANCE,inference_run=False,
        original_photos_approved=True,overlay_coordinate_rounding_px=0.001,
        independent_ground_truth=False,physical_click_accuracy_measured=False))
    assert all((SITE.parent/url.lstrip('/')).is_file() for d in [primary,additional,early] for r in d['frames'] for url in [r['source'],*[x['image'] for x in r['results'].values() if 'image' in x]])
    print('Export complete',flush=True)


if __name__=='__main__':main()
