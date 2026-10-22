"""Inference-only adapters: exact 6D rotation math and cached mesh topology.

Rotation conversion follows Meta's PyTorch3D (BSD); see LICENSE.pytorch3d.
"""
from pathlib import Path
import hashlib
import pickle

import numpy as np
import torch
from torch.nn import functional as F

MESH_CACHE = None


def rotation_6d_to_matrix(d6):
    # Same operations and row convention as PyTorch3D rotation_conversions.py.
    # Zhou et al., CVPR 2019; no compiled rendering dependency is required.
    a1, a2 = d6[..., :3], d6[..., 3:]
    b1 = F.normalize(a1, dim=-1)
    b2 = a2-(b1*a2).sum(-1, keepdim=True)*b1
    b2 = F.normalize(b2, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-2)


def spiral_transform(transform_fp, template_fp, ds_factors, seq_length, dilation):
    assert ds_factors == [2, 2, 2, 2]
    assert seq_length == [9, 9, 9, 9] and dilation == [1, 1, 1, 1]
    path = Path(transform_fp)
    with np.load(MESH_CACHE, allow_pickle=False) as cache:
        if str(cache['transform_sha256']) != hashlib.sha256(path.read_bytes()).hexdigest():
            raise RuntimeError('Mesh cache belongs to a different template')
        spirals = [torch.from_numpy(cache[f'spiral_{i}'].copy()) for i in range(4)]
    with path.open('rb') as handle:
        data = pickle.load(handle, encoding='latin1')

    def sparse(matrix):
        coo = matrix.tocoo()
        return torch.sparse_coo_tensor(
            torch.tensor(np.vstack([coo.row, coo.col]), dtype=torch.long),
            torch.tensor(coo.data, dtype=torch.float32), coo.shape)

    return spirals, [sparse(m) for m in data['down_transform']], [sparse(m) for m in data['up_transform']], data
