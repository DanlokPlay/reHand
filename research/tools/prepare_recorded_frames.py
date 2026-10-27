"""Prepare reviewed-later batches from finite video recordings. Opens no cameras."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
import uuid

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import cv2
import numpy as np
from rehand.training.dataset import DatasetSession,save_json
from rehand.training.offline_labels import OfflineModels,temporal_flags
from rehand.training.video_import import extract_recording
from rehand.training.review_location import publish_review


def crop_for_proposals(annotation,width,height):
    poses=[p['xy'] for p in annotation.get('proposals',[])]
    if not poses:return (0,0,width,height)
    xy=np.concatenate(poses);xy=xy[np.isfinite(xy).all(1)]
    xy=np.clip(xy,[0,0],[width-1,height-1])
    low,high=xy.min(0),xy.max(0);size=max(float(max(high-low))*1.6,180.)
    center=(low+high)/2
    left,top=np.maximum(0,np.floor(center-size/2)).astype(int)
    right,bottom=np.minimum([width,height],np.ceil(center+size/2)+1).astype(int)
    return tuple(map(int,(left,top,right,bottom)))


def choose_pilot(rows,count=32):
    marked=sorted([r for r in rows if r['marked']],key=lambda r:r['marker_distance'])
    chosen={r['video_index'] for r in marked[:min(16,count)]}
    for index in np.linspace(0,len(rows)-1,min(10,count),dtype=int):chosen.add(rows[index]['video_index'])
    hard=sorted(rows,key=lambda r:(len(r['annotation']['reasons']),r['annotation'].get('disagreement') or 0),reverse=True)
    for row in hard:
        if len(chosen)>=count:break
        chosen.add(row['video_index'])
    if len(chosen)>count:chosen=set(sorted(chosen)[:count])
    return [r for r in rows if r['video_index'] in chosen]


def save_batch(root,name,title,rows):
    roles={row['role'] for row in rows}
    if len(roles)!=1:raise ValueError('В одном пакете смешаны разные части выборки')
    session=DatasetSession(root,roles.pop(),folder=Path(root)/'sessions'/name)
    session.data.update(display_name=title,prepared=True)
    for row in sorted(rows,key=lambda r:r['source_timestamp']):
        image=cv2.imdecode(np.fromfile(row['cache_image'],np.uint8),cv2.IMREAD_COLOR)
        annotation=row['annotation'];xy=annotation['xy'];h,w=image.shape[:2]
        saved=session.add(image,row['source_timestamp'],row['source_sequence'],'Проверка модели, не метка касания',xy,
            provider=annotation['provider'],crop_rect=crop_for_proposals(annotation,w,h))
        for point,visible in zip(saved['keypoints'],annotation['visible']):
            if not visible:point[2]=0
        saved.update(source_timestamp=row['source_timestamp'],video_seconds=row['video_seconds'],
            video_index=row['video_index'],source_video_sha256=row['source_video_sha256'],
            source_recording=row['source_recording'],source_label='Телефон' if row['source_kind']=='scrcpy' else 'Вебка',
            review_reasons=annotation['reasons'],contact_hint=annotation.get('contact_hint'),
            model_disagreement=annotation.get('disagreement'),marker_distance=row['marker_distance'])
        session.save()
    return session


def prepare(recordings,count_per_video=500,work=None):
    run=datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:6]
    work=Path(work) if work else ROOT.parent/(ROOT.name+'-lab')/'prepared'/run
    work.mkdir(parents=True,exist_ok=False)
    dataset=(work/'review-data').resolve()
    all_rows=[];pilot=[];audits=[]
    models=None
    try:
        for folder in recordings:
            folder=Path(folder);cache=work/folder.name
            print('Extracting '+folder.name,flush=True)
            rows,audit=extract_recording(folder,cache/'frames',count_per_video);audits.append(audit)
            save_json(cache/'selected.json',rows)
            if models is None:models=OfflineModels()
            print('MediaPipe forward/backward '+folder.name,flush=True)
            forward=models.tracking_pass(rows);backward=models.tracking_pass(rows,reverse=True)
            save_json(cache/'forward.json',forward);save_json(cache/'backward.json',backward)
            for i,row in enumerate(rows):
                index=row['video_index'];nearby=None
                if forward[index] is None and backward[index] is None:
                    neighbors=[r for r in rows if abs(r['video_seconds']-row['video_seconds'])<=.3
                        and (forward[r['video_index']] is not None or backward[r['video_index']] is not None)]
                    if neighbors:
                        neighbor=min(neighbors,key=lambda r:abs(r['video_seconds']-row['video_seconds']))
                        nearby=forward[neighbor['video_index']] or backward[neighbor['video_index']]
                image=cv2.imdecode(np.fromfile(row['cache_image'],np.uint8),cv2.IMREAD_COLOR)
                row['annotation']=models.refine(image,forward[index],backward[index],marked=row['marked'],nearby=nearby)
                save_json(cache/f'{index:06d}-proposal.json',row)
                if (i+1)%25==0:print(f'{folder.name}: {i+1}/{len(rows)} proposals',flush=True)
            for i in range(1,len(rows)-1):
                if rows[i+1]['video_seconds']-rows[i-1]['video_seconds']<.8:
                    temporal_flags(rows[i]['annotation'],rows[i-1]['annotation'],rows[i+1]['annotation'])
            save_json(cache/'annotations.json',rows)
            preview=choose_pilot(rows);pilot.extend(preview)
            pilot_ids={r['video_index'] for r in preview}
            all_rows.extend(r for r in rows if r['video_index'] not in pilot_ids)
    finally:
        if models is not None:models.close()
    print('Writing review batches',flush=True)
    batches=[]
    for i,start in enumerate(range(0,len(all_rows),100),1):
        rows=all_rows[start:start+100]
        source='/'.join(sorted({'телефон' if r['source_kind']=='scrcpy' else 'вебка' for r in rows}))
        session=save_batch(dataset,f'{run}-part-{i:02d}',f'Пакет {i:02d} · {source}',rows)
        batches.append(str(session.folder))
    pilot_session=save_batch(dataset,f'{run}-pilot',f'ПРОБА · {len(pilot)} кадров · обе камеры',pilot)
    report=dict(format=1,dataset=str(dataset),work=str(work),pilot_session=str(pilot_session.folder),
        pilot_frames=len(pilot),total_frames=len(pilot)+len(all_rows),batches=batches,
        recordings=audits,reviewed_frames=0,training_started=False)
    report=publish_review(report)
    save_json(work/'report.json',report)
    print(json.dumps(report,ensure_ascii=True,indent=2),flush=True)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recordings',nargs='+',type=Path)
    parser.add_argument('--count-per-video',type=int,default=500)
    parser.add_argument('--work',type=Path)
    args=parser.parse_args();cv2.setNumThreads(2)
    prepare(args.recordings,args.count_per_video,args.work)
