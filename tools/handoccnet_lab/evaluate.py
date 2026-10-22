"""Compare pose models on private recorded crops; never opens camera or mouse."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
from types import SimpleNamespace as NS

import cv2
import numpy as np

from backend import HandOccNet, UPSTREAM_COMMIT

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rehand.hand.refiner import HandRefiner


def samples(recordings, stride):
    for folder in sorted(Path(recordings).glob('202*')):
        metadata = json.loads((folder/'example.json').read_text('utf8'))
        rows = [r for r in metadata['frames'] if r.get('image') and (folder/r['image']).is_file()]
        for row in rows[::stride]:
            yield folder, row


def crop_data(folder, row):
    image = cv2.imdecode(np.frombuffer((folder/row['image']).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    left, top, right, bottom = row['crop_rect']
    assert image.shape[:2] == (bottom-top, right-left)
    width, height = row['source_size']
    xy = np.array(row['image_points'], np.float32)[:, :2]*[width, height]-[left, top]
    low, high = xy.min(0), xy.max(0)
    size = float(max(high-low))*1.5  # official training box expansion
    center = (low+high)/2
    bbox = [*(center-size/2), size, size]
    return image, xy, bbox


def stats(values):
    return dict(n=len(values), median_ms=float(np.median(values)),
                p95_ms=float(np.percentile(values, 95)), min_ms=float(np.min(values)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lab', type=Path, required=True)
    parser.add_argument('--recordings', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--stride', type=int, default=1)
    args = parser.parse_args()
    assert args.stride > 0
    args.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(4)
    checkpoint = args.lab/'handoccnet_demo_model.pth.tar'
    model = HandOccNet(args.lab/'source', checkpoint)
    rtm = HandRefiner(ROOT/'assets/rtmpose_hand5.onnx')
    import mediapipe as mp
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(ROOT/'assets/hand_landmarker.task')),
        running_mode=mp.tasks.vision.RunningMode.IMAGE, num_hands=1,
        min_hand_detection_confidence=.45, min_hand_presence_confidence=.45,
        min_tracking_confidence=.42)
    rows = list(samples(args.recordings, args.stride))
    first, _, bbox = crop_data(*rows[0])
    with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
        for _ in range(20):
            model.predict(first, bbox)
        # Warm CPU models before measurements too.
        for _ in range(5):
            landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                        data=cv2.cvtColor(first, cv2.COLOR_BGR2RGB)))
        output = []
        for index, (folder, row) in enumerate(rows):
            image, old_xy, bbox = crop_data(folder, row)
            hon = model.predict(image, bbox)
            flipped = model.predict(image, bbox, flip=True)
            h, w = image.shape[:2]
            hand = NS(landmark=[NS(x=float(x/w), y=float(y/h)) for x, y in old_xy])
            for _ in range(5 if index == 0 else 1):
                refined, rtm_ms = rtm.predict(image, hand)
            refined_xy = [[p.x*w, p.y*h] for p in refined.landmark]
            # MP owns its detector; restore the original frame geometry. Outside
            # the saved crop is black, not recovered original background.
            source_w, source_h = row['source_size']
            left, top, right, bottom = row['crop_rect']
            mp_frame = np.zeros((source_h, source_w, 3), np.uint8)
            mp_frame[top:bottom, left:right] = image
            started = time.perf_counter()
            result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                                 data=cv2.cvtColor(mp_frame, cv2.COLOR_BGR2RGB)))
            mp_ms = (time.perf_counter()-started)*1000
            measured = None
            if result.hand_landmarks:
                measured = [[p.x*source_w-left, p.y*source_h-top] for p in result.hand_landmarks[0]]
            entry = dict(recording=folder.name, image=row['image'], at=row['at'],
                         source_image=str(folder/row['image']), bbox=bbox,
                         recorded_mp=old_xy.tolist(), handoccnet=hon,
                         handoccnet_flip=flipped, rtmpose=dict(xy=refined_xy, total_ms=rtm_ms),
                         mediapipe=dict(xy=measured, total_ms=mp_ms,
                                        side=result.handedness[0][0].category_name if result.handedness else None))
            output.append(entry)
            if (index+1) % 50 == 0:
                print(f'{index+1}/{len(rows)}', flush=True)
    torch = model.torch
    summary = dict(
        protocol='known recorded crop, no camera, no OS input, FP32 batch 1, serial models',
        limitations=['Already inspected data; no independent test labels or calibrated 3D ground truth.',
                     'IMAGE MediaPipe includes detection every frame; not live VIDEO tracking latency.',
                     'MP uses original frame size with black outside saved crop; recorded MP is actual live baseline.',
                     'Recorded crop has missing surrounding pixels; no full-frame search evaluation.',
                     'Left/right mirror variants retained separately, never best-of-frame selected.',
                     'No live click or release accuracy measured.'],
        upstream_commit=UPSTREAM_COMMIT,
        checkpoint_source='https://github.com/hongsukchoi/HandNeRF_RELEASE#quick-demo',
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0), mediapipe_version=mp.__version__,
        load_seconds=model.load_seconds, parameter_count=model.parameter_count,
        strict_weight_keys=model.weight_keys, warmups_handoccnet=20,
        images=len(output), stride=args.stride,
        peak_torch_allocated_mb=torch.cuda.max_memory_allocated()/1024**2,
        peak_torch_reserved_mb=torch.cuda.max_memory_reserved()/1024**2,
        handoccnet={key: stats([r['handoccnet'][key] for r in output])
                    for key in ['model_ms', 'prepare_ms', 'total_ms']},
        handoccnet_flip=stats([r['handoccnet_flip']['total_ms'] for r in output]),
        rtmpose=stats([r['rtmpose']['total_ms'] for r in output]),
        mediapipe=stats([r['mediapipe']['total_ms'] for r in output]),
        mediapipe_missing=sum(r['mediapipe']['xy'] is None for r in output))
    (args.output/'predictions.json').write_text(json.dumps(output), encoding='utf8')
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf8')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
