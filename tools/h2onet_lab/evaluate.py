"""Offline H2ONet experiment. No camera, new recording, or OS input."""
import argparse
import json
from pathlib import Path
import platform

import cv2
import numpy as np

from backend import H2ONet, UPSTREAM_COMMIT, CHECKPOINT_SHA256
from recordings import load_recordings, crop, context


def stats(values):
    return dict(n=len(values), median_ms=float(np.median(values)),
                p95_ms=float(np.percentile(values, 95)), min_ms=float(min(values)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lab', type=Path, required=True)
    p.add_argument('--recordings', type=Path, required=True)
    p.add_argument('--baseline', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--stride', type=int, default=1)
    args = p.parse_args()
    assert args.stride > 0
    args.output.mkdir(parents=True, exist_ok=True)
    baseline = {(r['recording'], r['image']): r for r in json.loads(args.baseline.read_text('utf8'))}
    cv2.setNumThreads(4)
    model = H2ONet(args.lab)
    results = []
    count = 0
    for folder, rows in load_recordings(args.recordings):
        cache = {}

        def frame(row):
            name = row['image']
            if name not in cache:
                image, bbox, _ = crop(row)
                cache[name] = (image, bbox)
            return cache[name]

        first, _ = context(rows, 0, model.frame_range)
        for _ in range(20):
            model.predict([frame(row) for row in first])
        for index in range(0, len(rows), args.stride):
            selected, history = context(rows, index, model.frame_range)
            data = [frame(row) for row in selected]
            native = model.predict(data)
            mirrored = model.predict(data, flip=True)
            current = rows[index]
            previous = baseline[(folder.name, current['image'])]
            assert previous['source_image'] == current['source_image']
            assert np.allclose(data[0][1], previous['bbox'])
            results.append(dict(
                recording=folder.name, image=current['image'], at=current['at'],
                source_image=current['source_image'], history=history,
                h2onet=native, h2onet_flip=mirrored,
                recorded_mp=previous['recorded_mp'], rtmpose=previous['rtmpose'],
                handoccnet=previous['handoccnet'], handoccnet_flip=previous['handoccnet_flip']))
            count += 1
            if count % 50 == 0:
                print(f'{count} images', flush=True)
    torch = model.torch
    summary = dict(
        upstream_commit=UPSTREAM_COMMIT, checkpoint_sha256=CHECKPOINT_SHA256,
        checkpoint_source='https://github.com/hxwork/H2ONet_Pytorch#testing',
        protocol='FP32, current+two past frames, known MP-derived crop, CUDA sync, no live input',
        python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0), parameter_count=model.parameter_count,
        weight_keys=model.weight_keys, load_seconds=model.load_seconds,
        input_size=model.input_shape, frame_range=model.frame_range,
        images=len(results), stride=args.stride,
        valid_context=sum(r['history']['valid'] for r in results),
        warmup_context=sum(r['history']['warmup'] for r in results),
        stale_context=sum(r['history']['stale'] for r in results),
        warmups_per_recording=20,
        h2onet={k:stats([r['h2onet'][k] for r in results]) for k in ['model_ms','prepare_ms','total_ms']},
        h2onet_flip=stats([r['h2onet_flip']['total_ms'] for r in results]),
        peak_torch_allocated_mb=torch.cuda.max_memory_allocated()/1024**2,
        peak_torch_reserved_mb=torch.cuda.max_memory_reserved()/1024**2,
        negative_projection_scales=sum(r[k]['projection_scale'] <= 0 for r in results for k in ['h2onet','h2onet_flip']),
        limitations=[
            'Previously inspected data; no independent 3D, angle, or complete contact labels.',
            'Only saved crops exist; frames with lost MP detection may not have images.',
            'Missing context: latest available earlier frame; warmup/stale explicitly marked.',
            '2D head is single-frame; 3D temporal result is shown as a separately fitted diagnostic projection.',
            '3D projection uses this model palm anchors only; no MP joint alignment.',
            'Native and mirror outputs retained separately; no best-of-frame selection.',
            'Baseline model predictions reused from prior run on the identical images; timings are not a simultaneous benchmark.',
            'No measured live clicks, drag releases, camera-to-screen latency, or reacquisition accuracy.'])
    (args.output/'predictions.json').write_text(json.dumps(results), encoding='utf8')
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2), encoding='utf8')
    print(json.dumps(summary,indent=2),flush=True)


if __name__ == '__main__':
    main()
