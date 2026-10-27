"""Bounded asynchronous recording of received frames with their real timestamps."""
from dataclasses import dataclass
from datetime import datetime,timezone
from fractions import Fraction
import json
import math
from pathlib import Path
import queue
import threading
import uuid

import cv2
import numpy as np

from ..clock import monotonic
from .dataset import save_json


class MP4Writer:
    def __init__(self,path,width,height,fps):
        import av
        self.av=av
        self.width,self.height=width,height
        self.container=av.open(str(path),'w',options={'movflags':'+faststart'})
        try:
            self.stream=self.container.add_stream('libx264',rate=Fraction(str(fps)).limit_denominator(1001))
            self.stream.width=(width+1)//2*2
            self.stream.height=(height+1)//2*2
            self.stream.pix_fmt='yuv420p'
            self.stream.time_base=Fraction(1,1_000_000)
            self.stream.codec_context.time_base=self.stream.time_base
            self.stream.codec_context.thread_count=2
            self.stream.codec_context.max_b_frames=0
            self.stream.options={'preset':'ultrafast','crf':'18','tune':'zerolatency'}
        except Exception:
            self.container.close()
            raise

    def write(self,image,pts):
        if self.width%2 or self.height%2:
            image=cv2.copyMakeBorder(image,0,self.height%2,0,self.width%2,cv2.BORDER_CONSTANT)
        frame=self.av.VideoFrame.from_ndarray(image,format='bgr24')
        frame.pts=pts
        frame.time_base=Fraction(1,1_000_000)
        for packet in self.stream.encode(frame):self.container.mux(packet)

    def close(self):
        try:
            for packet in self.stream.encode(None):self.container.mux(packet)
        finally:self.container.close()


@dataclass(frozen=True)
class RecordingStatus:
    folder: Path
    active: bool
    finishing: bool
    written: int
    accepted: int
    dropped: int
    upstream_skipped: int
    markers: int
    fps: float
    duration: float
    error: str


class VideoRecording:
    def __init__(self,root,role,metadata,source_key,*,clock=monotonic,queue_size=8,writer_factory=MP4Writer):
        if role not in ('train','val','test'):raise ValueError('Некорректное назначение серии')
        if not 1<=queue_size<=240:raise ValueError('Некорректный размер очереди записи')
        self.clock=clock
        self.started_at=clock()
        self.folder=Path(root)/(datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')+'-'+role+'-'+uuid.uuid4().hex[:6])
        self.folder.mkdir(parents=True,exist_ok=False)
        self.metadata=dict(format=1,kind='video-recording',role=role,created_at=datetime.now(timezone.utc).isoformat(),
            video='video.mp4',timestamps='frames.jsonl',markers_file='markers.jsonl',
            source=metadata,source_key=source_key,started_at=self.started_at,
            prediction_is_ground_truth=False,video_has_skeleton=False,video_mirrored=False,
            time_base='1/1000000',codec='H.264',crf=18,status='recording')
        save_json(self.folder/'session.json',self.metadata)
        self.source_key=source_key
        self.queue=queue.Queue(maxsize=queue_size)
        self.events=queue.SimpleQueue()
        self.writer_factory=writer_factory
        self.lock=threading.RLock()
        self.stopping=threading.Event()
        self.done=threading.Event()
        self.active=True
        self.error=''
        self.stop_reason=''
        self.accepted=self.written=self.dropped=self.upstream_skipped=self.ignored=0
        self.first_at=self.last_at=self.last_seen_at=None
        self.last_seen_sequence=None
        self.frame_size=self.sensor_size=None
        self.markers=[]
        self.thread=threading.Thread(target=self._worker,name='training-video-writer',daemon=False)
        self.thread.start()

    def submit(self,packet,source_key):
        with self.lock:
            if not self.active:return False
            if source_key!=self.source_key:
                self.stop('source_changed',error='Источник сменился. Запись завершена.');return False
            at=packet.timestamp
            if not math.isfinite(at) or at<self.started_at:
                self.ignored+=1;return False
            if (self.last_seen_at is not None and (at<=self.last_seen_at
                    or packet.sequence<=self.last_seen_sequence)):
                self.ignored+=1;return False
            image=np.asarray(packet.image)
            if image.ndim!=3 or image.shape[2]!=3 or image.dtype!=np.uint8:
                self.stop('invalid_frame',error='Камера вернула неподдерживаемый кадр.');return False
            h,w=image.shape[:2]
            sensor=tuple(packet.source_size or (w,h))
            if self.frame_size is not None and (self.frame_size!=(w,h) or self.sensor_size!=sensor):
                self.stop('size_changed',error='Размер кадра сменился. Начните отдельную запись.');return False
            self.frame_size,self.sensor_size=(w,h),sensor
            if self.last_seen_sequence is not None:
                self.upstream_skipped+=max(0,packet.sequence-self.last_seen_sequence-1)
            self.last_seen_at,self.last_seen_sequence=at,packet.sequence
            if self.queue.full():
                self.dropped+=1;return False
            if self.first_at is None:self.first_at=at
            self.queue.put_nowait((np.array(image,copy=True,order='C'),at,int(packet.sequence),sensor))
            self.accepted+=1
            return True

    def mark(self,frame_at=None,sequence=None):
        with self.lock:
            if not self.active:return False
            now=self.clock()
            at=frame_at if frame_at is not None and math.isfinite(frame_at) else now
            relative=at-self.first_at if self.first_at is not None else None
            row=dict(id=len(self.markers)+1,kind='problem',captured_at=at,pressed_at=now,
                source_sequence=sequence,video_seconds=max(0.,relative) if relative is not None else None,
                before_first_frame=relative is None or relative<0)
            self.markers.append(row);self.events.put(row)
            return True

    def stop(self,reason='user',*,error=''):
        with self.lock:
            self.active=False
            if not self.stop_reason:self.stop_reason=reason
            if error and not self.error:self.error=error
            self.stopping.set()

    def status(self):
        with self.lock:
            duration=self.last_at-self.first_at if self.last_at is not None else 0.
            fps=(self.written-1)/duration if self.written>1 and duration>0 else 0.
            return RecordingStatus(self.folder,self.active,not self.active and not self.done.is_set(),
                self.written,self.accepted,self.dropped,self.upstream_skipped,len(self.markers),fps,duration,self.error)

    def wait(self,timeout=None):return self.done.wait(timeout)

    def _worker(self):
        writer=None
        try:
            with (self.folder/'frames.jsonl').open('w',encoding='utf8') as times, \
                    (self.folder/'markers.jsonl').open('w',encoding='utf8') as markers:
                while True:
                    while not self.events.empty():
                        markers.write(json.dumps(self.events.get(),ensure_ascii=False)+'\n');markers.flush()
                    if self.stopping.is_set() and self.queue.empty():
                        while not self.events.empty():
                            markers.write(json.dumps(self.events.get(),ensure_ascii=False)+'\n')
                        break
                    try:image,at,sequence,sensor=self.queue.get(timeout=.05)
                    except queue.Empty:continue
                    if writer is None:
                        h,w=image.shape[:2]
                        fps=self.metadata['source'].get('fps') or 30
                        fps=float(fps) if math.isfinite(float(fps)) and float(fps)>0 else 30.
                        writer=self.writer_factory(self.folder/'video.mp4',w,h,fps)
                    pts=round((at-self.first_at)*1_000_000)
                    writer.write(image,pts)
                    row=dict(video_index=self.written,pts=pts,captured_at=at,source_sequence=sequence,
                        frame_size=[image.shape[1],image.shape[0]],source_size=list(sensor))
                    times.write(json.dumps(row)+'\n')
                    with self.lock:self.written+=1;self.last_at=at
                    if self.written%30==0:times.flush()
        except Exception as error:
            self.stop('writer_error',error='Не удалось записать видео: '+str(error))
        finally:
            if writer is not None:
                try:writer.close()
                except Exception as error:self.stop('finalize_error',error='Не удалось завершить видео: '+str(error))
            with self.lock:
                self.active=False
                state=self.status()
                self.metadata.update(status='error' if self.error else 'complete' if self.written else 'empty',
                    error=self.error,stop_reason=self.stop_reason,frames=self.written,accepted=self.accepted,
                    queue_dropped=self.dropped,upstream_skipped=self.upstream_skipped,ignored=self.ignored,
                    first_frame_at=self.first_at,last_frame_at=self.last_at,frame_size=self.frame_size,
                    source_size=self.sensor_size,encoded_size=[(n+1)//2*2 for n in self.frame_size] if self.frame_size else None,
                    duration=state.duration,measured_fps=state.fps,markers=self.markers)
                try:save_json(self.folder/'session.json',self.metadata)
                except Exception as error:self.error='Не удалось сохранить описание записи: '+str(error)
                self.done.set()
