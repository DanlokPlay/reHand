"""Check isolated trial EXE against source; never launch camera or OS input."""
import hashlib
import json
from pathlib import Path
import sys

from PyInstaller.archive.readers import CArchiveReader

from verify_release import normalized


ROOT = Path(__file__).resolve().parents[1]


def main():
    binary = ROOT/'dist-hamer/reHand-HaMeR.exe'
    archive = CArchiveReader(str(binary))
    modules = archive.open_embedded_archive('PYZ.pyz')
    names = ('tools.hamer_trial_app','tools.hamer_live_adapter','tools.hamer_transport')
    checks = {}
    for name in names:
        source = ROOT/Path(*name.split('.')).with_suffix('.py')
        checks[name] = normalized(compile(source.read_text('utf8'),name,'exec')) == normalized(modules.extract(name))
    assert all(checks.values()),checks
    assert not any(name=='torch' or name.startswith(('torch.','onnxruntime')) for name in modules.toc)
    assert not any(name.startswith(('tools.hamer_inference','tools.hamer_model_loader')) for name in modules.toc)
    assert not any(name=='rehand.evaluation' or name.startswith('rehand.evaluation.') for name in modules.toc)
    config = json.loads((binary.parent/'hamer-runtime.json').read_text('utf8'))
    workers = {}
    for name in ('hamer_worker.py','hamer_inference.py','hamer_model_loader.py'):
        deployed = binary.parent/'worker'/name
        workers[name] = deployed.read_bytes() == (ROOT/'tools'/name).read_bytes()
    workers['windows_timing.py'] = (binary.parent/'worker/windows_timing.py').read_bytes() == (ROOT/'rehand/windows_timing.py').read_bytes()
    assert all(workers.values()),workers
    assert Path(config['python']).is_file()
    result = dict(binary=str(binary),bytes=binary.stat().st_size,
                  sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                  source_modules=checks,worker_sources=workers,
                  torch_external=True,precision=config['precision'],sdpa=config['sdpa'],
                  cuda_graph=config.get('cuda_graph',False))
    result['fast_init'] = config.get('fast_init',False)
    destination = ROOT/'artifacts/recorded-video-preparation/hamer-trial-package.json'
    destination.write_text(json.dumps(result,indent=2),'utf8')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
