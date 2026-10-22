"""Run once in the isolated Python 3.9/OpenMesh helper, not the CUDA env."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import pickle

import numpy as np
import openmesh as om


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    script = args.source/'model/modules/utils/generate_spiral_seq.py'
    spec = importlib.util.spec_from_file_location('official_spirals', script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    template = args.source/'model/modules/template/transform.pkl'
    with template.open('rb') as handle:
        data = pickle.load(handle, encoding='latin1')
    arrays = {}
    for i in range(len(data['face'])-1):
        # Identical to upstream preprocess_spiral, preserving OpenMesh order.
        mesh = om.TriMesh(np.array(data['vertices'][i]), np.array(data['face'][i]))
        arrays[f'spiral_{i}'] = np.array(module.extract_spirals(mesh, 9, 1), dtype=np.int64)
    arrays['transform_sha256'] = np.array(hashlib.sha256(template.read_bytes()).hexdigest())
    arrays['generator_sha256'] = np.array(hashlib.sha256(script.read_bytes()).hexdigest())
    np.savez(args.output, **arrays)
    print(json.dumps({k: list(v.shape) for k, v in arrays.items()}))


if __name__ == '__main__':
    main()
