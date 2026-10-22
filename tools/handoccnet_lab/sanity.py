"""Check official image and crop-scale/mirroring sensitivity, without input."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from backend import HandOccNet
from evaluate import crop_data
from render import panel


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lab', type=Path, required=True)
    p.add_argument('--recording', type=Path, required=True)
    args = p.parse_args()
    m = HandOccNet(args.lab/'source', args.lab/'handoccnet_demo_model.pth.tar')
    reference = cv2.imread(str(args.lab/'source/demo/hand_image.png'))
    for _ in range(20):
        prediction = m.predict(reference, [0, 0, 256, 256])
    cells = [panel(reference, None, 'Official input'), panel(reference, prediction['xy'], 'Official prediction')]
    cv2.imencode('.png', np.hstack(cells))[1].tofile(str(args.lab/'public-sanity.png'))
    rows = json.loads((args.recording/'example.json').read_text('utf8'))['frames']
    selected = [min([r for r in rows if r.get('image')], key=lambda r: abs(r['at']-at)) for at in [.6, 2.705, 8.897]]
    outputs = []
    for row in selected:
        image, _, bbox = crop_data(args.recording, row)
        cx, cy = bbox[0]+bbox[2]/2, bbox[1]+bbox[3]/2
        cells = [panel(image, None, f'Original {row["at"]:.3f}s')]
        for expansion in [1., 1.25, 1.5, 2.]:
            size = bbox[2]*expansion/1.5
            box = [cx-size/2, cy-size/2, size, size]
            for flip in [False, True]:
                pred = m.predict(image, box, flip=flip)
                outputs.append(dict(image=row['image'], expansion=expansion, flip=flip, **pred))
                cells.append(panel(image, pred['xy'], f'{expansion}x mirror={flip}'))
        cv2.imencode('.png', np.hstack(cells))[1].tofile(str(args.lab/f'sensitivity-{row["image"]}'))
    (args.lab/'sensitivity.json').write_text(json.dumps(outputs), encoding='utf8')
    print('Public sanity and 3 x 8 sensitivity checks saved.', flush=True)


if __name__ == '__main__':
    main()
