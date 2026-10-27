"""Offline pose proposals. Agreement is a review aid, never ground truth."""
from dataclasses import dataclass
from types import SimpleNamespace as NS

import cv2
import numpy as np
import mediapipe as mp

from ..hand.landmarker import DEFAULT_HAND_MODEL

PALM=(0,5,9,13,17)


def rotated_xy(xy,k,width,height):
    xy=np.asarray(xy,float);x,y=xy.T;k%=4
    if k==0:return xy.copy()
    if k==1:return np.c_[y,width-1-x]
    if k==2:return np.c_[width-1-x,height-1-y]
    return np.c_[height-1-y,x]


def restored_xy(xy,k,width,height):
    return rotated_xy(xy,-k,height if k%2 else width,width if k%2 else height)


def as_hand(xy,w,h):
    return NS(landmark=[NS(x=float(x/w),y=float(y/h),z=0.) for x,y in xy])


def palm_span(xy):
    p=np.asarray(xy)[list(PALM)]
    return max(12.,float(np.linalg.norm(p[:,None]-p[None,:],axis=2).max()))


def valid_pose(xy,width,height):
    if xy is None:return False
    xy=np.asarray(xy)
    return (xy.shape==(21,2) and np.isfinite(xy).all()
        and palm_span(xy)>12 and np.all(xy>=np.array([-width,-height])*.3)
        and np.all(xy<np.array([width,height])*1.3))


def choose_proposal(proposals,width,height):
    proposals=[(name,np.asarray(xy,float)) for name,xy in proposals if valid_pose(xy,width,height)]
    if not proposals:return dict(xy=None,visible=[False]*21,provider='none',reasons=['pose_missing'],disagreement=None)
    names,poses=zip(*proposals);poses=np.stack(poses)
    span=float(np.median([palm_span(p) for p in poses]))
    distances=np.linalg.norm(poses[:,None]-poses[None,:],axis=-1)/span
    weights=np.ones(21);weights[[4,8]]=2
    scores=np.average(distances,axis=-1,weights=weights).mean(axis=1)
    outside=((poses<0)|(poses>=[width,height])).any(-1)
    scores+=outside.mean(axis=1)*.1
    index=int(scores.argmin());chosen=poses[index]
    spread=np.median(np.linalg.norm(poses-chosen,axis=-1),axis=0)/span
    visible=(chosen>=0).all(-1)&(chosen<[width,height]).all(-1)&(spread<.3)
    disagreement=float(np.median(distances))
    reasons=[]
    if len(poses)<3:reasons.append('few_proposals')
    mp_poses=[xy for name,xy in proposals if name.startswith('MP')]
    rtm_poses=[xy for name,xy in proposals if name.startswith('RTM')]
    if mp_poses and rtm_poses:
        cross=np.linalg.norm(np.median(mp_poses,axis=0)-np.median(rtm_poses,axis=0),axis=1)/span
        if np.median(cross)>.16 or cross[[4,8]].max()>.25:reasons.append('models_disagree')
        visible &= cross<.4
    if (~visible).any():reasons.append('uncertain_or_outside_joints')
    # This is a diagnostic hint, not a contact annotation.
    ratio=float(np.linalg.norm(chosen[4]-chosen[8])/span)
    hint='closed' if ratio<.25 else 'open' if ratio>.55 else 'uncertain'
    return dict(xy=chosen.tolist(),visible=visible.tolist(),provider=names[index],
        reasons=reasons,disagreement=disagreement,contact_hint=hint,
        proposals=[dict(provider=name,xy=xy.tolist()) for name,xy in proposals])


def temporal_flags(current,previous,following):
    if any(row.get('xy') is None for row in (current,previous,following)):return
    xy=np.asarray(current['xy']);span=palm_span(xy);predictions=[]
    for row in (previous,following):
        points=np.asarray(row['xy'])
        matrix,inliers=cv2.estimateAffinePartial2D(points[list(PALM)],xy[list(PALM)],
            method=cv2.RANSAC,ransacReprojThreshold=span*.15,maxIters=60)
        if matrix is None or inliers.sum()<4:return
        predictions.append(np.c_[points,np.ones(21)]@matrix.T)
    a,b=predictions
    suspect=(np.linalg.norm(xy-a,axis=1)>span*.55)&(np.linalg.norm(xy-b,axis=1)>span*.55)
    suspect&=np.linalg.norm(a-b,axis=1)<span*.25
    if suspect.any():
        current['visible']=[bool(v and not bad) for v,bad in zip(current['visible'],suspect)]
        if 'temporal_outlier' not in current['reasons']:current['reasons'].append('temporal_outlier')


class OfflineModels:
    def __init__(self):
        self.image=self.create(False)

    @staticmethod
    def create(video):
        return mp.tasks.vision.HandLandmarker.create_from_options(mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(DEFAULT_HAND_MODEL)),num_hands=1,
            running_mode=mp.tasks.vision.RunningMode.VIDEO if video else mp.tasks.vision.RunningMode.IMAGE,
            min_hand_detection_confidence=.35,min_hand_presence_confidence=.35,min_tracking_confidence=.4))

    @staticmethod
    def detect(model,image,stamp=None):
        h,w=image.shape[:2]
        data=mp.Image(image_format=mp.ImageFormat.SRGB,data=np.ascontiguousarray(image[:,:,::-1]))
        result=model.detect(data) if stamp is None else model.detect_for_video(data,stamp)
        if not result.hand_landmarks:return None
        return np.array([(p.x*w,p.y*h) for p in result.hand_landmarks[0]])

    def tracking_pass(self,frames,*,reverse=False):
        output={}
        model=self.create(True)
        order=list(reversed(frames)) if reverse else frames
        first=order[0]['video_seconds'] if order else 0.
        previous=-1
        try:
            for row in order:
                image=cv2.imdecode(np.fromfile(row['cache_image'],np.uint8),cv2.IMREAD_COLOR)
                stamp=max(previous+1,round(abs(row['video_seconds']-first)*1000));previous=stamp
                xy=self.detect(model,image,stamp)
                output[row['video_index']]=xy.tolist() if xy is not None else None
        finally:model.close()
        return output

    def refine(self,image,forward,backward,*,marked=False,nearby=None):
        h,w=image.shape[:2]
        proposals=[(name,xy) for name,xy in [('MP forward',forward),('MP backward',backward)] if valid_pose(xy,w,h)]
        independently=self.detect(self.image,image)
        if valid_pose(independently,w,h):proposals.append(('MP image',independently))
        seed=choose_proposal(proposals,w,h)
        borrowed=False
        if seed['xy'] is None and valid_pose(nearby,w,h):
            seed['xy']=np.asarray(nearby).tolist();borrowed=True
        if marked or len(proposals)<4:
            for k in (1,3):
                rotated=np.ascontiguousarray(np.rot90(image,k));xy=self.detect(self.image,rotated)
                if xy is not None:proposals.append((f'MP image rotation {k}',restored_xy(xy,k,w,h)))
        result=choose_proposal(proposals,w,h)
        if borrowed:result['reasons'].append('neighbor_box_only')
        if marked:result['reasons'].append('user_marker')
        return result

    def close(self):self.image.close()
