"""Explicit assistant labels for an isolated pose experiment, not user approval."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def load_labels(path):
    document=json.loads(Path(path).read_text('utf8'))
    if document.get('format')!=1 or document.get('author')!='assistant_visual':
        raise ValueError('Expected an explicitly authored assistant experiment')
    rows=[]
    for row in document['frames']:
        if not row.get('accepted'):continue
        if not row.get('inspected') or row.get('reviewer')!='assistant_visual' or row.get('no_hand'):
            raise ValueError('Uninspected or empty pose in the experiment')
        annotation=row['annotation'];xy=np.asarray(annotation['xy'],float);visible=np.asarray(annotation['visible'],bool)
        if xy.shape!=(21,2) or visible.shape!=(21,) or not np.isfinite(xy).all() or visible.sum()<3:
            raise ValueError('Invalid experimental keypoints')
        if np.any(xy[visible]<0) or np.any(xy[visible]>=row['source_size']):
            raise ValueError('Visible label outside the source image')
        digest=hashlib.sha256(Path(row['cache_image']).read_bytes()).hexdigest()
        if digest!=row['source_image_sha256']:raise ValueError('The labelled source image has changed')
        if not row.get('source_video_sha256'):raise ValueError('Missing source recording identity')
        rows.append(row)
    identities=[(r['source_video_sha256'],r['video_index']) for r in rows]
    if len(set(identities))!=len(identities):raise ValueError('Repeated source frame')
    if not rows:raise ValueError('No accepted assistant labels')
    return rows


def recording_folds(rows):
    sources=sorted({r['source_video_sha256'] for r in rows})
    if len(sources)<2:raise ValueError('At least two complete recordings are required')
    folds=[]
    for source in sources:
        train=[i for i,r in enumerate(rows) if r['source_video_sha256']!=source]
        held=[i for i,r in enumerate(rows) if r['source_video_sha256']==source]
        camera=rows[held[0]]['camera']
        folds.append(dict(name='held-out-'+camera,train=train,held_out=held,held_out_source=source))
    return folds


def box_from_prediction(row):
    # Keep this crop fixed when comparing weights; manual corrections must not
    # silently give the candidate an improved hand detector or a different box.
    proposals=row['annotation']['proposals']
    seed=next((p['xy'] for p in proposals if p['provider']=='MP forward'),None)
    if seed is None:seed=proposals[0]['xy']
    xy=np.asarray(seed,np.float32)
    low,high=xy.min(0),xy.max(0)
    return (low+high)/2,max(float(max(high-low))*1.25,32.)


def transform_xy(xy,matrix):
    return np.asarray(xy)@matrix[:,:2].T+matrix[:,2]


def prepare_sample(image,row,augmentation=None):
    center,size=box_from_prediction(row);center=center.copy();angle=0.;flip=False
    if augmentation:
        center+=np.asarray(augmentation.get('shift',(0.,0.)))*size
        size*=augmentation.get('scale',1.)
        angle=augmentation.get('angle',0.);flip=augmentation.get('flip',False)
    if not np.isfinite(size) or size<=0:raise ValueError('Invalid crop size')
    matrix=cv2.getRotationMatrix2D(tuple(map(float,center)),float(angle),256/size)
    matrix[:,2]+=128-center
    if flip:matrix[0]*=-1;matrix[0,2]+=255
    crop=cv2.warpAffine(image,matrix,(256,256))[:,:,::-1].astype(np.float32)
    crop=(crop-np.array([123.675,116.28,103.53],np.float32))/np.array([58.395,57.12,57.375],np.float32)
    xy=transform_xy(np.asarray(row['annotation']['xy'],np.float32),matrix)
    visible=np.array(row['annotation']['visible'],np.float32)
    visible*=((xy>=0)&(xy<256)).all(1)
    return np.ascontiguousarray(crop.transpose(2,0,1)),xy.astype(np.float32),visible,cv2.invertAffineTransform(matrix)


def summarize_errors(rows,predictions):
    if len(rows)!=len(predictions) or not rows:raise ValueError('A prediction is required for every evaluated frame')
    all_errors=[];tip_errors=[];manual_errors=[];normalized=[]
    for row,predicted in zip(rows,predictions):
        expected=np.asarray(row['annotation']['xy'],float);predicted=np.asarray(predicted,float)
        if predicted.shape!=(21,2) or not np.isfinite(predicted).all():raise ValueError('Invalid prediction')
        visible=np.array(row['annotation']['visible'],bool)
        errors=np.linalg.norm(predicted-expected,axis=1)
        all_errors.extend(errors[visible]);normalized.append(float(errors[visible].mean()/box_from_prediction(row)[1]))
        tip_mask=visible & np.isin(np.arange(21),(4,8));tip_errors.extend(errors[tip_mask])
        moved={c['joint'] for c in row.get('changes',[]) if c['action']=='place_visible_joint'}
        manual_errors.extend(errors[visible & np.isin(np.arange(21),list(moved))])
    mean=lambda values:float(np.mean(values)) if len(values) else None
    return dict(frames=len(rows),visible_joints=len(all_errors),epe_px=mean(all_errors),
        macro_nme_roi=mean(normalized),tip_4_8_epe_px=mean(tip_errors),tip_observations=len(tip_errors),
        manually_moved_epe_px=mean(manual_errors),manually_moved_observations=len(manual_errors))
