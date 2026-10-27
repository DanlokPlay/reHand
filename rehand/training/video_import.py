"""Frame selection and provenance for finite recordings, preserving clip splits."""
import hashlib
import json
from pathlib import Path

import av
import cv2
import numpy as np


def file_hash(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(4*1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()


def select_indices(times,count,markers=()):
    times=np.asarray(times,float)
    if len(times)==0 or not np.isfinite(times).all() or np.any(np.diff(times)<=0):
        raise ValueError('Времена кадров должны возрастать')
    if count<=0:raise ValueError('Нужно положительное число кадров')
    count=min(count,len(times));priority=set()
    for mark in markers:
        for offset in (-1.,-.5,-.2,0.,.2,.5,1.):
            priority.add(int(np.argmin(abs(times-(mark+offset)))))
    if len(priority)>count:
        priority=set(sorted(priority)[i] for i in np.linspace(0,len(priority)-1,count,dtype=int))
    selected=set(priority)
    for at in np.linspace(times[0],times[-1],max(0,count-len(selected))):
        selected.add(int(np.argmin(abs(times-at))))
    while len(selected)<count:
        distances=np.min(abs(times[:,None]-times[sorted(selected)][None,:]),axis=1)
        selected.add(int(distances.argmax()))
    return sorted(selected),priority


def extract_recording(folder,output,count):
    folder,output=Path(folder),Path(output)
    metadata=json.loads((folder/'session.json').read_text('utf8'))
    if metadata.get('status')!='complete':raise ValueError('Запись не завершена корректно')
    video=folder/metadata['video'];trace=[json.loads(s) for s in (folder/'frames.jsonl').read_text('utf8').splitlines()]
    if len(trace)!=metadata['frames']:raise ValueError('Число кадров в описании не совпадает с журналом')
    times=np.array([r['pts']/1e6 for r in trace])
    markers=[m['video_seconds'] for m in metadata.get('markers',[]) if m.get('video_seconds') is not None]
    indices,priority=select_indices(times,count,markers)
    wanted=set(indices);output.mkdir(parents=True,exist_ok=True)
    source_hash=file_hash(video);rows=[];decoded=0;max_error=0.
    with av.open(str(video)) as container:
        for i,frame in enumerate(container.decode(video=0)):
            if i>=len(trace):raise ValueError('Лишний кадр в видео')
            at=float(frame.pts*frame.time_base);error=abs(at-times[i]);max_error=max(max_error,error)
            if error>.002:raise ValueError('Время видео не совпадает с журналом')
            decoded+=1
            if i not in wanted:continue
            image=frame.to_ndarray(format='bgr24')
            width,height=trace[i]['frame_size'];image=image[:height,:width]
            destination=output/f'{i:06d}.jpg'
            ok,jpeg=cv2.imencode('.jpg',image,[cv2.IMWRITE_JPEG_QUALITY,96])
            if not ok:raise RuntimeError('Не удалось сохранить кадр')
            destination.write_bytes(jpeg.tobytes())
            distance=min((abs(at-m) for m in markers),default=None)
            rows.append(dict(video_index=i,video_seconds=at,source_timestamp=trace[i]['captured_at'],
                source_sequence=trace[i]['source_sequence'],source_video_sha256=source_hash,
                source_recording=str(folder),source_kind=metadata['source']['kind'],role=metadata['role'],
                marked=i in priority,marker_distance=distance,cache_image=str(destination),source_size=[width,height]))
    if decoded!=len(trace):raise ValueError('Видео обрывается раньше журнала')
    return rows,dict(recording=str(folder),video_sha256=source_hash,decoded=decoded,selected=len(rows),
        max_pts_error_ms=max_error*1000,role=metadata['role'],source_kind=metadata['source']['kind'],
        measured_fps=metadata['measured_fps'],queue_dropped=metadata['queue_dropped'],upstream_skipped=metadata['upstream_skipped'])
