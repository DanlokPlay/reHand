"""Technical comparison: direct 2D and fitted temporal 3D are clearly labelled."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

EDGES = [(0, b) for b in [1, 5, 9, 13, 17]]
EDGES += [(b+i, b+i+1) for b in [1, 5, 9, 13, 17] for i in range(3)]


def panel(image, xy, title, note=''):
    canvas = np.full((306, 256, 3), 23, np.uint8)
    scale = min(256/image.shape[1], 256/image.shape[0])
    w, h = round(image.shape[1]*scale), round(image.shape[0]*scale)
    left, top = (256-w)//2, 42+(256-h)//2
    canvas[top:top+h, left:left+w] = cv2.resize(image, (w, h))
    if xy is not None:
        points = (np.array(xy)*scale+[left, top]).round().astype(int)
        for a, b in EDGES:
            cv2.line(canvas,tuple(points[a]),tuple(points[b]),(240,210,160),1,cv2.LINE_AA)
        for i, point in enumerate(points):
            cv2.circle(canvas,tuple(point),4 if i in (4,8) else 2,
                       (110,255,110) if i==4 else (60,180,255) if i==8 else (255,240,220),-1)
    cv2.putText(canvas,title,(5,19),cv2.FONT_HERSHEY_SIMPLEX,.43,(240,240,240),1,cv2.LINE_AA)
    if note:
        cv2.putText(canvas,note,(5,36),cv2.FONT_HERSHEY_SIMPLEX,.38,(100,190,255),1,cv2.LINE_AA)
    return canvas


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('predictions',type=Path)
    p.add_argument('--times',default='.6,2.705,4.5,8.897,9.7')
    args = p.parse_args()
    rows = json.loads(args.predictions.read_text('utf8'))
    for recording in sorted({r['recording'] for r in rows}):
        available = [r for r in rows if r['recording']==recording]
        panels = []
        for at in map(float,args.times.split(',')):
            row = min(available,key=lambda r:abs(r['at']-at))
            image = cv2.imdecode(np.frombuffer(Path(row['source_image']).read_bytes(),np.uint8),cv2.IMREAD_COLOR)
            history = 'past: valid' if row['history']['valid'] else 'past: warmup' if row['history']['warmup'] else 'past: stale'
            items = [('Original',None,''),('Recorded MP',row['recorded_mp'],''),('RTMPose',row['rtmpose']['xy'],''),
                     ('H2O 2D current',row['h2onet']['xy'],''),('H2O 3D fitted',row['h2onet']['projected_xy'],history),
                     ('H2O 2D mirror',row['h2onet_flip']['xy'],''),('H2O 3D fitted mirror',row['h2onet_flip']['projected_xy'],history)]
            items = [(title, None, note+'; fit invalid') if '3D fitted' in title and row['h2onet_flip' if 'mirror' in title else 'h2onet']['projection_scale']<=0
                     else (title,xy,note) for title,xy,note in items]
            panels.append(np.hstack([panel(image,xy,f'{title} {row["at"]:.3f}s',note) for title,xy,note in items]))
        target = args.predictions.parent/f'{recording}-comparison.png'
        cv2.imencode('.png',np.vstack(panels))[1].tofile(str(target))
        print(target)


if __name__ == '__main__':
    main()
