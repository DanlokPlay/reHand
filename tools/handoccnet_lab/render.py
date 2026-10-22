"""Render diagnostic rows: original, recorded/current MP, RTM, HON, HON mirror."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

EDGES = [(0, 1), (0, 5), (0, 9), (0, 13), (0, 17)]
EDGES += [(b+i, b+i+1) for b in [1, 5, 9, 13, 17] for i in range(3)]


def panel(image, xy, title):
    canvas = np.full((306, 256, 3), 23, np.uint8)
    scale = min(256/image.shape[1], 256/image.shape[0])
    w, h = round(image.shape[1]*scale), round(image.shape[0]*scale)
    left, top = (256-w)//2, 42+(256-h)//2
    canvas[top:top+h, left:left+w] = cv2.resize(image, (w, h))
    if xy is not None:
        points = (np.array(xy)*scale+[left, top]).round().astype(int)
        for a, b in EDGES:
            cv2.line(canvas, tuple(points[a]), tuple(points[b]), (240, 210, 160), 1, cv2.LINE_AA)
        for i, p in enumerate(points):
            cv2.circle(canvas, tuple(p), 4 if i in (4, 8) else 2,
                       (110, 255, 110) if i == 4 else (60, 180, 255) if i == 8 else (255, 240, 220), -1)
    cv2.putText(canvas, title, (5, 19), cv2.FONT_HERSHEY_SIMPLEX, .46, (240, 240, 240), 1, cv2.LINE_AA)
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('predictions', type=Path)
    parser.add_argument('--times', default='0.6,2.705,4.5,8.897,9.7')
    args = parser.parse_args()
    rows = json.loads(args.predictions.read_text('utf8'))
    for rec in sorted({r['recording'] for r in rows}):
        available = [r for r in rows if r['recording'] == rec]
        panels = []
        for at in map(float, args.times.split(',')):
            r = min(available, key=lambda r: abs(r['at']-at))
            image = cv2.imdecode(np.frombuffer(Path(r['source_image']).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            items = [('Original', None), ('Recorded MP', r['recorded_mp']),
                     ('Current MP IMAGE', r['mediapipe']['xy']), ('RTMPose', r['rtmpose']['xy']),
                     ('HandOccNet', r['handoccnet']['xy']), ('HandOccNet mirror', r['handoccnet_flip']['xy'])]
            panels.append(np.hstack([panel(image, xy, f'{title} {r["at"]:.3f}s') for title, xy in items]))
        target = args.predictions.parent/f'{rec}-comparison.png'
        cv2.imencode('.png', np.vstack(panels))[1].tofile(str(target))
        print(target)


if __name__ == '__main__':
    main()
