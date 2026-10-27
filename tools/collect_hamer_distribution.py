"""Record imported packages after real CUDA inference, for an isolated bundle.

Run with the existing Python 3.9 worker. Output is private build metadata only.
"""
import argparse
import importlib.metadata as metadata
import json
from pathlib import Path
import sys

import numpy as np

from hamer_inference import HamerInference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    engine = HamerInference(json.loads(args.config.read_text('utf8')))
    result = engine.infer(np.zeros((256,256,3),np.uint8),[0,0,256,256],True)
    roots = [Path(p).resolve() for p in sys.path if p and 'site-packages' in p and Path(p).is_dir()]
    selected = {}
    for module in list(sys.modules.values()):
        filename = getattr(module,'__file__',None)
        if not filename:
            continue
        path = Path(filename).resolve()
        for root in roots:
            try:
                relative = path.relative_to(root)
            except ValueError:
                continue
            top = relative.parts[0]
            if top.endswith(('.pth','.egg-link')) or top=='__pycache__':
                continue
            selected[top] = str(root/top)
    for top,path in list(selected.items()):
        source=Path(path)
        for name in (top+'.libs',top+'_python.libs'):
            if (source.parent/name).is_dir():
                selected[name]=str(source.parent/name)
    distributions=[]
    for dist in metadata.distributions(path=[str(p) for p in roots]):
        files=dist.files or []
        names={str(p).replace('\\','/').split('/')[0] for p in files}
        tops=set((dist.read_text('top_level.txt') or '').split())
        if names.intersection(selected) or tops.intersection({Path(p).stem for p in selected}):
            location=Path(dist._path)
            if location.is_dir():
                selected[location.name]=str(location)
                distributions.append(dict(name=dist.metadata['Name'],version=dist.version))
                # Windows wheels may keep their native dependencies beside
                # the main package, e.g. numpy.libs / scipy.libs.
                for name in names:
                    if name.endswith('.libs') and (location.parent/name).is_dir():
                        selected[name]=str(location.parent/name)
    data=dict(base_prefix=sys.base_prefix,packages=selected,distributions=distributions,
              points=len(result['xy']),python=sys.version,source_config=str(args.config.resolve()))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(data,indent=2),'utf8')
    print('Imported package entries:',len(selected),'distributions:',len(distributions),flush=True)


if __name__=='__main__':main()
