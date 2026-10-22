"""Read existing private crops and select strictly causal recorded context."""
import bisect
import json
from pathlib import Path

import cv2
import numpy as np


def load_recordings(root):
    for folder in sorted(Path(root).glob('202*')):
        metadata = json.loads((folder/'example.json').read_text('utf8'))
        rows = []
        for index, row in enumerate(metadata['frames']):
            if row.get('image') and (folder/row['image']).is_file():
                rows.append(dict(row, frame_index=index, source_image=str(folder/row['image'])))
        if rows:
            yield folder, rows


def crop(row):
    image = cv2.imdecode(np.frombuffer(Path(row['source_image']).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    left, top, right, bottom = row['crop_rect']
    assert image.shape[:2] == (bottom-top, right-left)
    w, h = row['source_size']
    xy = np.array(row['image_points'], np.float32)[:, :2]*[w, h]-[left, top]
    low, high = xy.min(0), xy.max(0)
    size = float(max(high-low))*1.5
    center = (low+high)/2
    bbox = [*(center-size/2), size, size]
    return image, bbox, xy


def context(rows, index, offsets=(5, 10)):
    indices = [r['frame_index'] for r in rows]
    current = rows[index]
    selected = [current]
    warmup, stale = False, False
    for offset in offsets:
        target = current['frame_index']-offset
        previous_index = bisect.bisect_right(indices, target)-1
        if previous_index < 0:
            previous_index = 0
            warmup = True
        previous = rows[previous_index]
        assert previous['at'] <= current['at']
        actual_offset = current['frame_index']-previous['frame_index']
        stale |= actual_offset > offset+2
        selected.append(previous)
    return selected, dict(warmup=warmup, stale=stale,
                          valid=not (warmup or stale),
                          frame_indices=[r['frame_index'] for r in selected],
                          ages_ms=[(current['at']-r['at'])*1000 for r in selected])
