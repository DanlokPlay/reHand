"""Real-image CUDA Graph parity against the already completed eager predictions."""
import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from hamer_inference import HamerInference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config','reference','predictions','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text('utf8'))
    config['cuda_graph'] = True
    started = time.perf_counter()
    stages = []
    engine = HamerInference(config,progress=lambda stage:stages.append(
        dict(stage=stage,seconds=time.perf_counter()-started)))
    initialized_seconds = time.perf_counter()-started
    rows = json.loads(args.predictions.read_text('utf8'))
    reference = json.loads(args.reference.read_text('utf8'))['results']['backbone_fp16_sdpa']
    records = []
    for i,row in enumerate(rows):
        image = cv2.imdecode(np.fromfile(row['cache_image'],np.uint8),cv2.IMREAD_COLOR)
        center = np.asarray(row['center'])
        side = row['effective_square_roi']*.75
        records.append(engine.infer(image,np.r_[center-side/2,center+side/2]))
        if i%25 == 0:
            print('graph',i+1,'/',len(rows),flush=True)
    errors = np.linalg.norm(np.asarray([r['xy'] for r in records])-
                            np.asarray([r['xy'] for r in reference]),axis=2)
    summary = dict(images=len(rows),graph_vs_eager_px=dict(mean=float(errors.mean()),
                   p95=float(np.percentile(errors,95)),max=float(errors.max())),
                   times={field:float(np.median([r[field] for r in records]))
                          for field in ('preparation_ms','inference_ms','total_ms')},
                   peak_cuda_mib=torch.cuda.max_memory_allocated()/1024**2,
                   initialized_seconds=initialized_seconds,startup_stages=stages,
                   fast_init=config.get('fast_init',False))
    args.out.write_text(json.dumps(dict(summary=summary,results=records),indent=2),'utf8')
    print(json.dumps(summary,indent=2),flush=True)


if __name__ == '__main__':
    main()
