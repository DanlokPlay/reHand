"""Select fixed failure-marker clips, without annotation or live camera use."""
import argparse
import bisect
import hashlib
import json
from pathlib import Path
import sys

import av
import cv2
import mediapipe as mp
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from rehand.hand.landmarker import DEFAULT_HAND_MODEL


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    cv2.setNumThreads(1);rows=[];clips=[]
    specs=[('webcam','20261022-140043-train-29d6f4',[24.7382,86.6898]),
           ('phone','20261022-140315-train-6979ab',[17.7223,76.88795])]
    for camera,name,markers in specs:
        folder=Path('D:/_reHand-lab/recordings')/name
        meta=[json.loads(s) for s in (folder/'frames.jsonl').read_text('utf8').splitlines()]
        pts=[r['pts']/1e6 for r in meta];digest=hashlib.sha256((folder/'video.mp4').read_bytes()).hexdigest()
        ranges=[]
        for number,at in enumerate(markers):
            first=bisect.bisect_left(pts,at-.6);last=bisect.bisect_right(pts,at+.6)-1
            start=max(0,first-40);end=min(len(meta)-1,last+40)
            clip=f'{camera}-{number+1}'
            options=mp.tasks.vision.HandLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(DEFAULT_HAND_MODEL)),
                running_mode=mp.tasks.vision.RunningMode.VIDEO,num_hands=1,min_hand_detection_confidence=.45,min_hand_presence_confidence=.45,min_tracking_confidence=.42)
            ranges.append(dict(clip=clip,start=start,end=end,first=first,last=last,model=mp.tasks.vision.HandLandmarker.create_from_options(options),previous=None,previous_at=-1))
            clips.append(dict(id=clip,camera=camera,marker_seconds=at,target_indices=[first,last],context_indices=[start,end]))
        try:
            with av.open(str(folder/'video.mp4')) as container:
                for index,frame in enumerate(container.decode(video=0)):
                    if index>ranges[-1]['end']:break
                    selected=[r for r in ranges if r['start']<=index<=r['end']]
                    if not selected:continue
                    at=float(frame.pts*frame.time_base);assert abs(at-pts[index])<.002
                    image=frame.to_ndarray(format='bgr24');height,width=image.shape[:2]
                    small=cv2.resize(image,(640,round(height*640/width)),interpolation=cv2.INTER_AREA)
                    rgb=mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(small,cv2.COLOR_BGR2RGB))
                    for clip in selected:
                        result=clip['model'].detect_for_video(rgb,round(at*1000))
                        xy=[[float(v.x*width),float(v.y*height)] for v in result.hand_landmarks[0]] if result.hand_landmarks else None
                        if xy is not None:clip['previous']=xy;clip['previous_at']=at
                        seed=xy if xy is not None else clip['previous'] if at-clip['previous_at']<=.2 else None
                        if seed is None:raise RuntimeError(f'No independent source crop in {clip["clip"]}, frame {index}')
                        path=args.out/f'{clip["clip"]}-{index:05d}.jpg'
                        if not cv2.imwrite(str(path),image,[cv2.IMWRITE_JPEG_QUALITY,96]):raise OSError(path)
                        rows.append(dict(camera=camera,clip=clip['clip'],video_index=index,video_seconds=at,cache_image=str(path.resolve()),
                                         source_image_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),source_video_sha256=digest,source_size=[width,height],
                                         target=clip['first']<=index<=clip['last'],mp_xy=xy,crop_source='current MP' if xy is not None else 'past MP, <=200ms',
                                         annotation=dict(proposals=[dict(provider='MP source',xy=seed)])))
        finally:
            for clip in ranges:clip['model'].close()
        print(camera,'clips extracted',flush=True)
    document=dict(kind='fixed user-failure-marker clips, native recorded frames, no pose or contact ground truth',frames=rows,clips=clips)
    (args.out/'all-frames.json').write_text(json.dumps(document,indent=2),'utf8')
    document['frames']=[r for r in rows if r['target']]
    (args.out/'target-frames.json').write_text(json.dumps(document,indent=2),'utf8')
    print('context frames',len(rows),'target frames',len(document['frames']),flush=True)


if __name__=='__main__':main()
