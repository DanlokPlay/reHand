"""Offline comparison on an explicitly supplied hand recording.

Run: py -3.12 -m experiments.selective_redetection.evaluate --trace <json>
No camera, application settings or operating-system mouse API is accessed.
The saved video is reconstructed to its original input coordinates before
the same 640-pixel resize used by the application.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import av
import cv2
import mediapipe as mp
import numpy as np

from rehand.hand.controller import HandController
from rehand.hand.cursor import AbsolutePalmMapper, AdaptiveCursorSmoother, PalmPoseEstimator, ScreenRect
from rehand.hand.gesture_engine import GestureEngine
from rehand.hand.gestures import observe_gestures
from rehand.hand.pinch_pointer import PinchPointerGuard
from .recovery import GuardedActions, SelectiveRecovery, as_landmarks

ROOT = Path(__file__).resolve().parents[2]


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def source_manifest():
    files = sorted((ROOT / "rehand").rglob("*.py")) + [ROOT / "main.py", ROOT / "dist/reHand.exe"]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def create_model(mode):
    return mp.tasks.vision.HandLandmarker.create_from_options(mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(ROOT / "assets/hand_landmarker.task")),
        running_mode=getattr(mp.tasks.vision.RunningMode, mode), num_hands=1,
        min_hand_detection_confidence=.45, min_hand_presence_confidence=.45, min_tracking_confidence=.42))


def points(result):
    return np.array([[p.x,p.y,p.z] for p in result.hand_landmarks[0]]) if result.hand_landmarks else None


def load_frames(trace):
    data = json.loads(trace.read_text(encoding="utf-8"))
    crop = data["crop"]
    images = []
    with av.open(str(trace.with_suffix(".mkv"))) as video:
        assert not video.streams.audio
        for frame in video.decode(video=0):
            native = np.zeros((data["input_size"][1], data["input_size"][0], 3), np.uint8)
            native[crop["top"]:crop["bottom"],crop["left"]:crop["right"]] = frame.to_ndarray(format="bgr24")
            image = cv2.resize(native, (640,360), interpolation=cv2.INTER_AREA)
            images.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    assert len(images) == len(data["frames"])
    return data, images


class Replay:
    """Shared original mapper/smoother/guard; action gate differs by experiment.

    This is a synchronous measurement replay, not a measurement of the live
    application's acquisition, watchdog or latest-frame scheduling.
    """
    def __init__(self, guarded):
        self.gate = GuardedActions() if guarded else None
        self.controller = self.gate.controller if guarded else HandController()
        self.engine = GestureEngine()
        self.mapper = AbsolutePalmMapper(ScreenRect(0,0,1920,1080))
        self.pose = PalmPoseEstimator()
        self.smoother = AdaptiveCursorSmoother()
        self.pointer = PinchPointerGuard(self.mapper.screen)
        self.position = (960,540)
        self.smoother.reset(*self.position, now=1)
        self.events = []

    def update(self, value, now, palm_valid=True, fingers_valid=True, completed_at=None):
        hand = as_landmarks(value) if value is not None else None
        measured = observe_gestures(hand, frame_aspect=640/360,
            already_pressed=self.controller.pinch_was_pressed,
            dragging=self.controller.pinch_dragging) if hand is not None else None
        if self.gate:
            commands = self.gate.update(measured, now, present=hand is not None,
                reliable=fingers_valid, completed_at=completed_at)
        elif hand is None:
            commands = self.controller.set_hand_missing(now)
            self.engine.reset()
        else:
            observation = self.engine.update(measured, now)
            commands = self.controller.update(observation, now=now, pinch_available=observation.pinch_available)
        target = None
        if hand is not None and palm_valid:
            pose = self.pose.update(hand,640,360,now)
            target = self.mapper.map_pose(pose,640,360,now)
            if measured is not None and fingers_valid:
                motion = self.pointer.update(target,self.position,measured,self.controller.pinch_state,now)
                if motion.reanchor:
                    self.smoother.reset(*motion.target,now=now)
                position = motion.target if motion.held else self.smoother.update(*motion.target,now=now,movement_scale=motion.scale)
            else:
                # Do not drive the pinch pointer from invalid finger geometry.
                position = self.smoother.update(*target,now=now)
            if position is not None:
                self.position = position
        for command in commands:
            self.events.append(dict(time=now-1,type=command.type.value,position=list(self.position)))
        return dict(position=list(self.position),target=target,pressed=self.controller.state.mouse_pressed,
            state=self.controller.pinch_state.value,events=[c.type.value for c in commands])


def statistics(rows):
    def steps(key, indices, validity=None):
        values = []
        for a,b in zip(rows,rows[1:]):
            if a[key] is None or b[key] is None or validity and not (a[validity] and b[validity]):
                continue
            pa,pb=np.asarray(a[key])[:,:2]*[640,360],np.asarray(b[key])[:,:2]*[640,360]
            values.extend(np.linalg.norm(pb[indices]-pa[indices],axis=1).tolist())
        return dict(max=float(max(values,default=0)),p95=float(np.percentile(values,95)) if values else None,pairs=len(values))
    costs=[r['total_ms'] for r in rows]
    return dict(frames=len(rows),hand_frames=sum(r['raw'] is not None for r in rows),
        palm_valid=sum(r['palm_valid'] for r in rows),fingers_valid=sum(r['fingers_valid'] for r in rows),
        independent_checks=sum(r['checked'] for r in rows),reasons=dict(Counter(r['reason'] for r in rows)),
        raw_tips_step_px=steps('raw',[4,8]),candidate_tips_step_px=steps('candidate',[4,8],'fingers_valid'),
        raw_palm_step_px=steps('raw',[0,5,9,13,17]),candidate_palm_step_px=steps('candidate',[0,5,9,13,17],'palm_valid'),
        mean_ms=float(np.mean(costs)),median_ms=float(np.median(costs)),p95_ms=float(np.percentile(costs,95)),max_ms=float(max(costs)),
        results_over_90ms=sum(cost>90 for cost in costs),
        video_mean_ms=float(np.mean([r['video_ms'] for r in rows])),
        baseline_events=[dict(t=r['t'],types=r['baseline']['events']) for r in rows if r['baseline']['events']],
        candidate_events=[dict(t=r['t'],types=r['guarded']['events']) for r in rows if r['guarded']['events']],
        baseline_pressed_frames=sum(r['baseline']['pressed'] for r in rows),
        candidate_pressed_frames=sum(r['guarded']['pressed'] for r in rows))


def run(images, times, label, output, *, tuning=None):
    recovery=SelectiveRecovery() if tuning is None else SelectiveRecovery(tuning)
    baseline,guarded=Replay(False),Replay(True)
    rows=[]
    with create_model('VIDEO') as video,create_model('IMAGE') as image_model:
        for rgb,t in zip(images,times):
            image=mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb)
            started=time.perf_counter_ns()
            raw=points(video.detect_for_video(image, max(1,round((t+1)*1000))))
            video_ms=(time.perf_counter_ns()-started)/1e6
            fresh=[None]
            def redetect():
                fresh[0]=points(image_model.detect(image))
                return fresh[0]
            decision=recovery.update(raw,t+1,(640,360),redetect)
            total_ms=(time.perf_counter_ns()-started)/1e6
            original=baseline.update(raw,t+1)
            candidate=guarded.update(decision.points,t+1,decision.palm_valid,decision.fingers_valid,
                completed_at=t+1+total_ms/1000)
            rows.append(dict(t=t,raw=raw.tolist() if raw is not None else None,
                candidate=decision.points.tolist() if decision.points is not None else None,
                image=fresh[0].tolist() if fresh[0] is not None else None,
                palm_valid=decision.palm_valid,fingers_valid=decision.fingers_valid,
                checked=decision.checked,reason=decision.reason,palm_residual=decision.palm_residual,
                tip_residual=decision.tip_residual,video_ms=video_ms,total_ms=total_ms,
                baseline=original,guarded=candidate))
    write(output/f'{label}.json',rows)
    summary=statistics(rows)
    print(label,json.dumps(summary,ensure_ascii=False),flush=True)
    return summary


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--trace',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=ROOT/'.superpowers/brainstorm/selective-redetection-20261015')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    before=source_manifest()
    write(args.output/'production-before.json',before)
    data,images=load_frames(args.trace)
    times=[row['time']-data['started_at'] for row in data['frames']]
    summary=dict(tuning=asdict(SelectiveRecovery().tuning),trace_sha256=hashlib.sha256(args.trace.read_bytes()).hexdigest(),cases={})
    for name,at in (('open_palm',3.02),('frontal_pinch',7.5),('turned_pinch',14.825)):
        index=min(range(len(times)),key=lambda i:abs(times[i]-at))
        summary['cases'][name]=run([images[index]]*120,[i/30 for i in range(120)],name,args.output)
        summary['cases'][name]['source_time']=times[index]
    summary['cases']['clip']=run(images,times,'clip',args.output)
    after=source_manifest()
    assert after==before,'Active application changed during evaluation'
    write(args.output/'production-after.json',after)
    write(args.output/'summary.json',summary)
    print('Production unchanged; evaluation saved',args.output,flush=True)


if __name__=='__main__':
    main()
