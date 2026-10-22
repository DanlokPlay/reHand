"""Isolated official HandOccNet runner; no app, camera, or mouse dependencies."""
from pathlib import Path
import hashlib
import inspect
import subprocess
import sys
import time

import cv2
import numpy as np


UPSTREAM_COMMIT = '65ba997c9ce88947f70453fa0ac6c1e7d052660f'
CHECKPOINT_SHA256 = 'f2b4404ddec67d9ba1171c413e3cc7b6597efa061948da761a0b32874419a8cf'


def prepare_source(source):
    """Two exact compatibility changes; learned inference remains unchanged."""
    changes = [
        ('main/model.py', 'backbone = FPN(pretrained=True)',
         'backbone = FPN(pretrained=False)'),
        ('common/utils/mano.py',
         "self.left_layer = ManoLayer(mano_root=osp.join(cfg.mano_path, 'mano', 'models'), flat_hand_mean=False, use_pca=False, side='left')",
         'self.left_layer = None'),
    ]
    for relative, before, after in changes:
        path = source / relative
        text = path.read_text('utf8')
        if before in text:
            assert text.count(before) == 1
            path.write_text(text.replace(before, after), encoding='utf8')
        elif after not in text:
            raise RuntimeError(f'Unexpected upstream code: {relative}')


class HandOccNet:
    def __init__(self, source, checkpoint, device='cuda'):
        started = time.perf_counter()
        source = Path(source).resolve()
        commit = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
        if commit != UPSTREAM_COMMIT:
            raise RuntimeError(f'Unsupported HandOccNet revision: {commit}')
        with Path(checkpoint).open('rb') as handle:
            digest = hashlib.file_digest(handle, 'sha256').hexdigest()
        if digest != CHECKPOINT_SHA256:
            raise RuntimeError('Unexpected or incomplete HandOccNet checkpoint')
        prepare_source(source)
        # Chumpy's legacy MANO pickle needs removed aliases on Python 3.12.
        if not hasattr(inspect, 'getargspec'):
            inspect.getargspec = inspect.getfullargspec
        for name, value in dict(bool=bool, int=int, float=float, complex=complex,
                                object=object, str=str, unicode=str).items():
            if name not in np.__dict__:
                setattr(np, name, value)
        sys.path[:0] = [str(source/'main'), str(source/'common')]
        import torch
        from model import get_model
        from utils.preprocessing import generate_patch_image
        self.torch = torch
        self.device = device
        torch.set_num_threads(4)
        torch.backends.cudnn.benchmark = True
        self.model = get_model('test')
        checkpoint_data = torch.load(checkpoint, map_location='cpu', weights_only=True)
        weights = checkpoint_data['network']
        weights = {k.removeprefix('module.'): v for k, v in weights.items()}
        self.model.load_state_dict(weights, strict=True)
        self.model = self.model.to(device).eval()
        self.patch_image = generate_patch_image
        self.load_seconds = time.perf_counter()-started
        self.weight_keys = len(weights)
        self.parameter_count = sum(p.numel() for p in self.model.parameters())

    def sync(self):
        if self.device.startswith('cuda'):
            self.torch.cuda.synchronize()

    def predict(self, bgr, bbox, *, flip=False):
        """bbox is already expanded/square. Return image pixels and metric 3D."""
        self.sync()
        started = time.perf_counter()
        image = bgr[:, ::-1] if flip else bgr
        bbox = np.asarray(bbox, dtype=np.float32).copy()
        if flip:
            bbox[0] = bgr.shape[1]-1-(bbox[0]+bbox[2])
        patch, _, inverse = self.patch_image(
            image[:, :, ::-1].astype(np.float32), bbox, 1., 0., False, (256, 256))
        tensor = self.torch.from_numpy(np.ascontiguousarray(patch.transpose(2, 0, 1)[None]/255.)).to(self.device)
        self.sync()
        prepared = time.perf_counter()
        with self.torch.inference_mode():
            result = self.model({'img': tensor}, {}, {}, 'test')
        self.sync()
        inferred = time.perf_counter()
        xy = result['joints_coord_img'][0].cpu().numpy()*256
        xy = np.c_[xy, np.ones(21)] @ inverse.T
        xyz = result['joints_coord_cam'][0].cpu().numpy()
        if flip:
            xy[:, 0] = bgr.shape[1]-1-xy[:, 0]
            xyz[:, 0] *= -1
        if xy.shape != (21, 2) or xyz.shape != (21, 3) or not np.isfinite(xy).all() or not np.isfinite(xyz).all():
            raise RuntimeError('Invalid HandOccNet output')
        return dict(xy=xy.tolist(), xyz=xyz.tolist(),
                    model_ms=(inferred-prepared)*1000,
                    prepare_ms=(prepared-started)*1000,
                    total_ms=(time.perf_counter()-started)*1000)
