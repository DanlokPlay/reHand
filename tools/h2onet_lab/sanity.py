"""Validate preprocessing/geometry and inspect scale, mirror, and past context."""
import argparse
import ast
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.transforms import ToTensor

from backend import H2ONet
from h2o_compat import rotation_6d_to_matrix
from recordings import load_recordings, crop, context
from render import panel


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lab', type=Path, required=True)
    p.add_argument('--recordings', type=Path, required=True)
    p.add_argument('--public-image', type=Path, required=True)
    args = p.parse_args()
    model = H2ONet(args.lab)
    reference_file = args.lab/'pytorch3d-rotation-conversions.py'
    tree = ast.parse(reference_file.read_text('utf8'))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name=='rotation_6d_to_matrix')
    module = ast.Module(body=[function],type_ignores=[])
    namespace = dict(torch=torch,F=torch.nn.functional)
    exec(compile(module,str(reference_file),'exec'),namespace)
    generator = torch.Generator().manual_seed(431)
    rotations = torch.randn(100,6,generator=generator)
    torch.testing.assert_close(rotation_6d_to_matrix(rotations),namespace['rotation_6d_to_matrix'](rotations),rtol=0,atol=0)
    synthetic = [dict(frame_index=i,at=i/30) for i in range(31)]
    selected, flags = context(synthetic,10)
    assert [r['frame_index'] for r in selected]==[10,5,0] and flags['valid']
    _, flags = context(synthetic,3)
    assert flags['warmup'] and not flags['valid']
    _, flags = context([synthetic[0],synthetic[20]],1)
    assert flags['stale'] and not flags['valid']
    folder, rows = next(load_recordings(args.recordings))
    index = min(range(len(rows)),key=lambda i:abs(rows[i]['at']-2.705))
    selected, history = context(rows,index)
    frames = [(image,bbox) for image,bbox,_ in map(crop,selected)]
    image,bbox = frames[0]
    tensor,inverse,_ = model.prepare(image,bbox)
    patch,affine,_ = model.patch_image(image[:,:,::-1].astype(np.float32),np.asarray(bbox,np.float32),1.,0.,False,(128,128))
    torch.testing.assert_close(tensor,(ToTensor()(patch.astype(np.float32))/255.)[None],rtol=0,atol=0)
    points = np.array([[0.,0.],[73.,21.],[255.,255.]])
    transformed = np.c_[points,np.ones(3)]@affine.T
    restored = np.c_[transformed,np.ones(3)]@inverse.T
    np.testing.assert_allclose(points,restored,atol=3e-5)
    with_history = model.predict(frames)
    duplicated = model.predict([frames[0]]*3)
    uv_delta = float(np.max(np.abs(np.array(with_history['xy'])-duplicated['xy'])))
    mesh_delta = float(np.sqrt(np.mean(np.square(np.array(with_history['mesh_xyz'])-duplicated['mesh_xyz'])))*1000)
    assert uv_delta<.001 and mesh_delta>1e-5
    mirrored = model.predict(frames,flip=True)
    flipped_frames = []
    for im,box in frames:
        box = np.array(box).copy(); box[0]=im.shape[1]-1-(box[0]+box[2])
        flipped_frames.append((np.ascontiguousarray(im[:,::-1]),box))
    reference = model.predict(flipped_frames)
    xy = np.array(reference['xy']);xy[:,0]=image.shape[1]-1-xy[:,0]
    xyz = np.array(reference['mesh_xyz']);xyz[:,0]*=-1
    np.testing.assert_allclose(mirrored['xy'],xy,atol=.001)
    np.testing.assert_allclose(mirrored['mesh_xyz'],xyz,atol=1e-6)
    public = cv2.imdecode(np.frombuffer(args.public_image.read_bytes(),np.uint8),cv2.IMREAD_COLOR)
    result = model.predict([(public,[0,0,public.shape[1],public.shape[0]])]*3)
    cells = [panel(public,None,'Public grasp image'),panel(public,result['xy'],'H2O 2D current'),panel(public,result['projected_xy'],'H2O 3D fitted')]
    cv2.imencode('.png',np.hstack(cells))[1].tofile(str(args.lab/'public-sanity.png'))
    sensitivities = []
    for target in [.6,2.705,8.897]:
        index = min(range(len(rows)),key=lambda i:abs(rows[i]['at']-target))
        selected,_ = context(rows,index)
        original_frames = [(im,box) for im,box,_ in map(crop,selected)]
        image = original_frames[0][0]
        panels = [panel(image,None,f'Original {rows[index]["at"]:.3f}s')]
        for expansion in [1.,1.25,1.5,2.]:
            changed = []
            for im,box in original_frames:
                size=box[2]*expansion/1.5
                center=np.array(box[:2])+box[2]/2
                changed.append((im,[*(center-size/2),size,size]))
            for flip in [False,True]:
                output = model.predict(changed,flip=flip)
                sensitivities.append(dict(image=rows[index]['image'],expansion=expansion,flip=flip,**output))
                panels.append(panel(image,output['xy'],f'2D {expansion}x mirror={flip}'))
        cv2.imencode('.png',np.hstack(panels))[1].tofile(str(args.lab/f'sensitivity-{rows[index]["image"]}'))
    (args.lab/'sensitivity.json').write_text(json.dumps(sensitivities),encoding='utf8')
    validation = dict(strict_weight_keys=model.weight_keys,rotation_matches_pytorch3d_exactly=True,
                      input_matches_official_transform_exactly=True,affine_roundtrip=True,
                      causal_context_and_missing_history=True,mirror_2d_3d_roundtrip=True,
                      current_2d_max_difference_pixels=uv_delta,temporal_mesh_difference_rms_mm=mesh_delta,
                      temporal_check_has_valid_history=history['valid'],camera_used=False,os_input_used=False)
    (args.lab/'validation.json').write_text(json.dumps(validation,indent=2),encoding='utf8')
    print(json.dumps(validation,indent=2),flush=True)


if __name__ == '__main__':
    main()
