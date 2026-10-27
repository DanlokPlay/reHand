"""Compare real MediaPipe/HaMeR backends on saved data, never a camera/OS mouse.

Each run uses a new Python process. No model is trained, no settings are saved.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from rehand.clock import monotonic
from rehand.evaluation.metrics import contact_metrics, pose_metrics, replay_metrics, validate_replay_frames
from rehand.evaluation.resources import ResourceSampler
from rehand.hand.cursor import AbsolutePalmMapper, ScreenRect
from rehand.hand.gestures import observe_gestures
from rehand.hand.landmarker import AsyncHandLandmarker
from rehand.hand.runtime import HandInputRuntime
from rehand.hand.simple_pipeline import SimpleHandPipeline
from rehand.virtual_mouse import VirtualMouse
from rehand.windows_timing import InputTiming
from tools.hamer_live_adapter import HamerLandmarker


def read(path):
    return json.loads(Path(path).read_text('utf-8-sig'))


def save(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), 'utf8')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def image(path, expected_sha=None):
    payload = Path(path).read_bytes()
    if expected_sha and hashlib.sha256(payload).hexdigest() != expected_sha:
        raise ValueError(f'Image changed: {path}')
    value = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
    if value is None:
        raise ValueError(f'Cannot decode: {path}')
    return value


def factory(args):
    # Single-image accuracy has no valid tracking history. Both detectors use
    # IMAGE mode there; replay keeps the exact VIDEO-mode production adapters.
    if args.backend == 'mediapipe':
        return AsyncHandLandmarker(static_image_mode=args.mode=='accuracy')
    options = {}
    if args.mode == 'accuracy':
        import mediapipe as mp
        from rehand.hand.landmarker import DEFAULT_HAND_MODEL
        class StaticDetector:
            def __init__(self):
                self.detector = mp.tasks.vision.HandLandmarker.create_from_options(
                    mp.tasks.vision.HandLandmarkerOptions(
                        base_options=mp.tasks.BaseOptions(model_asset_path=str(DEFAULT_HAND_MODEL)),
                        running_mode=mp.tasks.vision.RunningMode.IMAGE,num_hands=1,
                        min_hand_detection_confidence=.45,min_hand_presence_confidence=.45,
                        min_tracking_confidence=.42))
            def detect_for_video(self, frame, stamp):
                return self.detector.detect(frame)
            def close(self):
                self.detector.close()
        options['detector_factory'] = StaticDetector
    return HamerLandmarker(args.config, args.result.with_suffix('.worker.log'), **options)


class CountMouse(VirtualMouse):
    def __init__(self, screen):
        super().__init__(screen)
        self.commands = Counter()

    def move_to(self, *args):
        self.commands['move'] += 1
        return super().move_to(*args)

    def click(self):
        self.commands['click'] += 1
        return True

    def double_click(self):
        self.commands['double_click'] += 1
        return True

    def left_down(self):
        if not self.left_pressed:
            self.commands['left_down'] += 1
        return super().left_down()

    def left_up(self):
        if self.left_pressed:
            self.commands['left_up'] += 1
        return super().left_up()


def replay(args, model, sampler):
    document = read(args.frames)
    rows = document['frames']
    validate_replay_frames(rows)
    screen = ScreenRect(0, 0, 1920, 1080)
    mouse = CountMouse(screen)
    pipeline = SimpleHandPipeline(model, AbsolutePalmMapper(screen, True), visible_contact=True)
    runtime = HandInputRuntime(pipeline, mouse)
    clips = []
    first_result_seconds = None
    try:
        for name in dict.fromkeys(r['clip'] for r in rows):
            selected = [r for r in rows if r['clip'] == name]
            images = [image(r['cache_image'], r['source_image_sha256']) for r in selected]
            runtime.resume()
            pipeline.controller.state.enabled = False
            # A source cut invalidates a VIDEO detector. Measure reacquisition
            # explicitly, then compare steady streams, rather than spending
            # a three-second clip on construction of the next detector graph.
            warm_started = monotonic()
            runtime.process_frame(images[0], warm_started, runtime.begin())
            while model.latest(warm_started-1e-6) is None:
                runtime.poll()
                if monotonic()-warm_started > 45:
                    raise TimeoutError('Detector did not reacquire after source reset')
                time.sleep(.002)
            runtime.poll()
            warm_seconds = monotonic()-warm_started
            pipeline.controller.state.enabled = True
            commands_before = mouse.commands.copy()
            base = monotonic()+.03
            offset = selected[0]['video_seconds']
            duration = selected[-1]['video_seconds']-offset
            after, index = warm_started, 0
            samples = []
            cpu_start = sampler.cpu_seconds()
            wall_start = monotonic()
            sampler.phase = name
            # Allow the final source frame to finish; late results retain their
            # real age, and are included once instead of re-stamped as fresh.
            while monotonic() < base+duration+.35:
                now = monotonic()
                newest = None
                while index < len(selected) and base+selected[index]['video_seconds']-offset <= now:
                    newest = index
                    index += 1
                if newest is not None:
                    at = base+selected[newest]['video_seconds']-offset
                    runtime.process_frame(images[newest], at, runtime.begin())
                runtime.poll()
                packet = model.latest(after)
                if packet is not None:
                    after = packet.source_timestamp
                    if first_result_seconds is None:
                        first_result_seconds = packet.completed_at-base
                    samples.append(dict(source_s=after-base, completed_s=packet.completed_at-base,
                        age_ms=1000*(packet.completed_at-after), hands=len(packet.hands),
                        state=pipeline.session.state.value, button=mouse.left_pressed,
                        phase=pipeline.controller.pinch_state.value))
                if runtime.error:
                    raise RuntimeError(runtime.error)
                time.sleep(.002)
            elapsed = monotonic()-wall_start
            cpu_percent = 100*(sampler.cpu_seconds()-cpu_start)/elapsed
            runtime.suspend()
            if mouse.left_pressed:
                raise AssertionError('Mouse remained pressed')
            stats = replay_metrics(samples, duration)
            stats.update(clip=name, camera=selected[0]['camera'], source_frames=len(selected),
                         source_seconds=duration, cpu_percent_one_core=cpu_percent,
                         reacquisition_seconds=warm_seconds,
                         commands=dict(mouse.commands-commands_before), samples=samples)
            clips.append(stats)
            sampler.phase = 'between_clips'
            del images
            print(args.backend, name, round(stats['results_per_second'], 2), 'results/s', flush=True)
        return dict(clips=clips, first_source_result_seconds=first_result_seconds,
                    commands=dict(mouse.commands), final_button_pressed=mouse.left_pressed,
                    physical_temporal_click_accuracy=False)
    finally:
        runtime.close()
        pipeline.close()
        if not pipeline.wait_closed(10):
            raise RuntimeError('Model did not close')


def contact_rows(path):
    d = read(path)
    for index, row in enumerate(d['frames']):
        if row.get('reviewed'):
            yield dict(id=f'user-{index}', camera='user-session', expected=row['contact'],
                       cache_image=str(path.parent/row['image']), image_sha=row['sha256'],
                       source='user_reviewed_contact_only')


def pose_rows(path):
    # Strict integrity/provenance checks from the existing preparation tool.
    from rehand.training.experiment_data import load_labels, box_from_prediction
    for row in load_labels(path):
        yield dict(id=f'{row["camera"]}-{row["video_index"]}', camera=row['camera'],
                   expected_xy=row['annotation']['xy'], visible=row['annotation']['visible'],
                   moved=[c['joint'] for c in row.get('changes', []) if c['action']=='place_visible_joint'],
                   scale_px=box_from_prediction(row)[1], cache_image=row['cache_image'],
                   image_sha=row['source_image_sha256'], source='assistant_visual_not_expert')


def predict_one(model, frame):
    # IMAGE detectors have no history. A new generation would unnecessarily
    # rebuild HaMeR's detector for every independent image.
    at = monotonic()
    model.submit(frame, at)
    deadline = monotonic()+10
    while monotonic() < deadline:
        packet = model.latest(at-1e-6)
        if packet is not None:
            return packet
        time.sleep(.002)
    raise TimeoutError('No model response on image')


def classify(hand, aspect):
    if hand is None:
        return 'unavailable'
    measured = observe_gestures(hand.landmarks, frame_aspect=aspect,
                                world_landmarks=hand.world_landmarks, visible_contact=True)
    if not measured.pinch_available:
        return 'unavailable'
    return 'closed' if measured.pinch_pressed else 'open' if measured.pinch_released else 'uncertain'


def accuracy(args, model, sampler):
    contacts, poses = [], []
    try:
        for group, rows in (('contact', contact_rows(args.user_session)), ('pose', pose_rows(args.pose_labels))):
            sampler.phase = group
            for row in rows:
                frame = image(row['cache_image'], row['image_sha'])
                packet = predict_one(model, frame)
                hand = packet.hands[0] if packet.hands else None
                row['xy'] = ([[p.x*frame.shape[1], p.y*frame.shape[0]] for p in hand.landmarks.landmark]
                             if hand else None)
                if group == 'contact':
                    row['predicted'] = classify(hand, frame.shape[1]/frame.shape[0])
                    contacts.append(row)
                else:
                    poses.append(row)
            print(args.backend, group, len(contacts if group=='contact' else poses), flush=True)
        result = dict(contact=contact_metrics(contacts),
                      pose_by_camera={camera: pose_metrics([r for r in poses if r['camera']==camera])
                                      for camera in sorted({r['camera'] for r in poses})},
                      contacts=contacts, poses=poses,
                      pose_provenance='assistant_visual; incomplete corrections; not independent expert ground truth',
                      static_independent_images=True, detector_mode='IMAGE',
                      camera_opened=False, os_mouse_used=False)
        return result
    finally:
        model.close()
        if not model.wait_closed(10):
            raise RuntimeError('Model did not close')


def child(args):
    args.result.parent.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    timing = InputTiming(prioritize=True)
    timing.set_active(True)
    sampler = ResourceSampler()
    started = monotonic()
    model = None
    try:
        model = factory(args)
        init_seconds = monotonic()-started
        sampler.phase = 'ready'
        time.sleep(.3)
        ready_resources = list(sampler.samples[-1:])
        result = (replay(args, model, sampler) if args.mode=='replay' else accuracy(args, model, sampler))
        result.update(backend=args.backend, mode=args.mode, model_constructor_seconds=init_seconds,
                      ready_resources=ready_resources, resources=sampler.samples,
                      camera_opened=False, os_mouse_used=False)
        save(args.result, result)
    finally:
        if model is not None:
            model.close()
            model.wait_closed(10)
        sampler.close()
        timing.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--frames', type=Path, required=True)
    p.add_argument('--user-session', type=Path, required=True)
    p.add_argument('--pose-labels', type=Path, required=True)
    p.add_argument('--out', type=Path)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--backend', choices=('mediapipe','hamer'))
    p.add_argument('--mode', choices=('replay','accuracy'), default='replay')
    p.add_argument('--result', type=Path)
    args = p.parse_args()
    if args.backend:
        child(args)
        return
    if args.out is None or args.repeats < 1:
        p.error('--out and positive --repeats required')
    validate_replay_frames(read(args.frames)['frames'])
    args.out.mkdir(parents=True, exist_ok=False)
    import psutil
    import mediapipe
    environment = dict(platform=platform.platform(), python=sys.version,
                       processor=platform.processor(), logical_cores=os.cpu_count(),
                       ram_gib=psutil.virtual_memory().total/1024**3,
                       mediapipe=mediapipe.__version__, opencv=cv2.__version__, numpy=np.__version__)
    manifest = dict(environment=environment, repetitions=args.repeats, inputs={
        key: dict(path=str(getattr(args,key).resolve()), sha256=sha(getattr(args,key)))
        for key in ('config','frames','user_session','pose_labels')}, runs=[])
    import shutil
    source_files = [Path(__file__), ROOT/'tools/hamer_inference.py', ROOT/'tools/hamer_model_loader.py',
                    ROOT/'tools/hamer_live_adapter.py', ROOT/'tools/hamer_transport.py']
    source_files += list((ROOT/'rehand/hand').glob('*.py'))+list((ROOT/'rehand/evaluation').glob('*.py'))
    manifest['source_sha256'] = {}
    for source in source_files:
        relative = source.relative_to(ROOT)
        target = args.out/'source-as-run'/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,target)
        manifest['source_sha256'][relative.as_posix()] = sha(source)
    save(args.out/'manifest.json', manifest)
    jobs = [('replay', i+1, backend) for i in range(args.repeats)
            for backend in (('mediapipe','hamer') if i%2==0 else ('hamer','mediapipe'))]
    jobs += [('accuracy', 1, b) for b in ('mediapipe','hamer')]
    for mode, repeat, backend in jobs:
        result = args.out/f'{mode}-{backend}-{repeat}.json'
        command = [sys.executable, str(Path(__file__).resolve()), '--backend', backend,
                   '--mode', mode, '--result', str(result)]
        for key in ('config','frames','user_session','pose_labels'):
            command += ['--'+key.replace('_','-'), str(getattr(args,key).resolve())]
        log = result.with_suffix('.log')
        with log.open('w', encoding='utf8') as stream:
            subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                           check=True, creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0), timeout=240)
        manifest['runs'].append(dict(mode=mode,repeat=repeat,backend=backend,path=str(result.resolve())))
        save(args.out/'manifest.json', manifest)
        print('Completed:', mode, backend, repeat, flush=True)
    print('Results:', args.out.resolve(), flush=True)


if __name__ == '__main__':
    main()
