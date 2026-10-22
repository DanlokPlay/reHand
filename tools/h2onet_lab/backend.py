"""Official H2ONet three-frame CUDA inference, isolated from reHand runtime."""
from contextlib import contextmanager
from pathlib import Path
import hashlib
import inspect
import json
import os
import subprocess
import sys
import time
from types import SimpleNamespace as NS

import numpy as np

UPSTREAM_COMMIT = 'aee644e0eb6722e82bcbf62c0ce3cc4f31503826'
CHECKPOINT_SHA256 = 'fd174165a1b8e197653c25ec69854f5f878d80cbdaceb1af32d60a2317f6d9b9'


@contextmanager
def working_directory(path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def prepare_source(source):
    changes = [
        ('from pytorch3d import transforms as p3dt', 'import h2o_compat as p3dt'),
        ('from model.modules.utils.read import spiral_tramsform',
         'from h2o_compat import spiral_transform as spiral_tramsform'),
        ('model/h2onet/template/', 'model/modules/template/'),
    ]
    path = source/'model/model.py'
    text = path.read_text('utf8')
    for before, after in changes:
        if before in text:
            text = text.replace(before, after)
        elif after not in text:
            raise RuntimeError(f'Unexpected upstream code: {before}')
    path.write_text(text, encoding='utf8')


def palm_projection(xyz, xy):
    """Diagnostic weak perspective, fitted ONLY to this model's palm anchors."""
    anchors = [0, 5, 9, 13, 17]
    x, y = np.asarray(xyz)[anchors, :2], np.asarray(xy)[anchors]
    xc, yc = x.mean(0), y.mean(0)
    denominator = np.square(x-xc).sum()
    if denominator < 1e-10:
        raise RuntimeError('Degenerate model palm')
    scale = float(((x-xc)*(y-yc)).sum()/denominator)
    shift = yc-scale*xc
    return np.asarray(xyz)[:, :2]*scale+shift, scale, shift


class H2ONet:
    def __init__(self, lab):
        started = time.perf_counter()
        self.lab = Path(lab).resolve()
        source = self.lab/'source'
        revision = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
        if revision != UPSTREAM_COMMIT:
            raise RuntimeError(f'Unsupported revision: {revision}')
        with (self.lab/'dexycb_h2onet_mf.pth').open('rb') as handle:
            if hashlib.file_digest(handle, 'sha256').hexdigest() != CHECKPOINT_SHA256:
                raise RuntimeError('Unexpected checkpoint')
        prepare_source(source)
        if not hasattr(inspect, 'getargspec'):
            inspect.getargspec = inspect.getfullargspec
        for name, value in dict(bool=bool, int=int, float=float, complex=complex,
                                object=object, str=str, unicode=str).items():
            if name not in np.__dict__:
                setattr(np, name, value)
        sys.path.insert(0, str(source))
        import torch
        import h2o_compat
        h2o_compat.MESH_CACHE = self.lab/'spirals.npz'
        self.torch = torch
        torch.set_num_threads(4)
        torch.backends.cudnn.benchmark = True
        cfg = json.loads((source/'experiment/multi_frame_dexycb/stage_2/cfg.json').read_text('utf8'), object_hook=lambda d: NS(**d))
        cfg.model.pretrain = False  # full trained checkpoint follows, strict load
        self.frame_range = cfg.data.frame_range
        self.input_shape = tuple(cfg.data.input_img_shape)
        with working_directory(source):
            from model.model import H2ONet_MF
            from common.utils.preprocessing import generate_patch_image
            self.model = H2ONet_MF(cfg)
        weights = torch.load(self.lab/'dexycb_h2onet_mf.pth', map_location='cpu', weights_only=True)['state_dict']
        weights = {k.removeprefix('module.'): v for k, v in weights.items()}
        # Parent revision had this unused parameter; latest removed it without
        # changing forward. Restore storage to load the entire published file.
        copy = weights.get('mano_joint_reg_copy')
        assert copy is not None and copy.shape == (21, 778)
        self.model.register_parameter('mano_joint_reg_copy', torch.nn.Parameter(torch.empty_like(copy), requires_grad=False))
        self.model.load_state_dict(weights, strict=True)
        self.weight_keys = len(weights)
        self.parameter_count = sum(p.numel() for p in self.model.parameters())
        self.model = self.model.cuda().eval()
        self.patch_image = generate_patch_image
        self.load_seconds = time.perf_counter()-started

    def prepare(self, image, bbox, *, flip=False):
        patch, affine, inverse = self.patch_image(
            image[:, :, ::-1].astype(np.float32), np.asarray(bbox, np.float32),
            1., 0., flip, self.input_shape)
        tensor = self.torch.from_numpy(np.ascontiguousarray(patch.transpose(2, 0, 1)[None]/255.))
        return tensor, inverse, image.shape[1]

    def predict(self, frames, *, flip=False):
        """frames: [(current_image,bbox),(past_short,bbox),(past_long,bbox)]."""
        assert len(frames) == 3
        torch = self.torch
        torch.cuda.synchronize()
        started = time.perf_counter()
        prepared = [self.prepare(image, bbox, flip=flip) for image, bbox in frames]
        inputs = {f'img_{i}': item[0].cuda() for i, item in enumerate(prepared)}
        torch.cuda.synchronize()
        ready = time.perf_counter()
        with torch.inference_mode():
            output = self.model(inputs)
        torch.cuda.synchronize()
        inferred = time.perf_counter()
        xy = output['pred_joints_img'][0].cpu().numpy()*self.input_shape[1]
        xy = np.c_[xy, np.ones(21)] @ prepared[0][1].T
        xyz = output['pred_joints3d_w_gr'][0].cpu().numpy()
        # Keep author's joint output AND joints from final fused/rotated mesh.
        with torch.inference_mode():
            mesh_joints = self.model.mano_joint_reg @ output['pred_verts3d_w_gr'][0]
        mesh_xyz = mesh_joints.cpu().numpy()
        occ = output['pred_occ'][0].softmax(0)[1].cpu().numpy()
        if flip:
            xy[:, 0] = prepared[0][2]-1-xy[:, 0]
            xyz[:, 0] *= -1
            mesh_xyz[:, 0] *= -1
        projected, scale, shift = palm_projection(mesh_xyz, xy)
        for points, shape in [(xy, (21, 2)), (xyz, (21, 3)), (mesh_xyz, (21, 3))]:
            if points.shape != shape or not np.isfinite(points).all():
                raise RuntimeError('Invalid model output')
        return dict(xy=xy.tolist(), xyz=xyz.tolist(), mesh_xyz=mesh_xyz.tolist(),
                    projected_xy=projected.tolist(), occlusion=occ.tolist(),
                    projection_scale=scale, projection_shift=shift.tolist(),
                    model_ms=(inferred-ready)*1000, prepare_ms=(ready-started)*1000,
                    total_ms=(time.perf_counter()-started)*1000)
