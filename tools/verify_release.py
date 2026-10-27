"""Verify the packaged program against current sources, without input or cameras."""
import hashlib
import argparse
import json
import marshal
import types
from pathlib import Path

from PyInstaller.archive.readers import CArchiveReader


ROOT = Path(__file__).resolve().parents[1]
# These modules are used only by tools/* and are intentionally unreachable
# from the packaged camera/control and annotation-editor entry points.
OFFLINE_ONLY_MODULES = {
    'rehand.hand.refiner', 'rehand.hand.continuity',
}


def normalized(value):
    if not isinstance(value, types.CodeType):
        return value
    return (value.co_code, tuple(normalized(item) for item in value.co_consts),
            value.co_names, value.co_varnames, value.co_freevars, value.co_cellvars,
            value.co_argcount, value.co_posonlyargcount, value.co_kwonlyargcount,
            value.co_flags, value.co_stacksize, value.co_exceptiontable)


def main(*, binary=None, entry='main.py', report=None):
    binary = Path(binary) if binary is not None else ROOT/'dist-clean/reHand.exe'
    archive = CArchiveReader(str(binary))
    modules = archive.open_embedded_archive('PYZ.pyz')
    checks = {}
    for path in (ROOT/'rehand').rglob('*.py'):
        parts = path.relative_to(ROOT).with_suffix('').parts
        name = '.'.join(parts[:-1] if parts[-1] == '__init__' else parts)
        if (name in OFFLINE_ONLY_MODULES or name == 'rehand.training' or name.startswith('rehand.training.')
                or name == 'rehand.evaluation' or name.startswith('rehand.evaluation.')):
            assert name not in modules.toc, 'Offline experiment helper unexpectedly bundled: '+name
            continue
        checks[name] = (name in modules.toc and normalized(compile(path.read_text(encoding='utf-8'), name, 'exec'))
                        == normalized(modules.extract(name)))
    rehand_names = set(checks)
    launcher_files = ('main.py',)
    for filename in dict.fromkeys(launcher_files):
        name = Path(filename).stem
        embedded = marshal.loads(archive.extract(name)) if name in archive.toc else modules.extract(name)
        checks[name] = normalized(compile((ROOT/filename).read_text('utf8'),name,'exec')) == normalized(embedded)
    assert all(checks.values()), checks
    actual = {name for name in modules.toc if name == 'rehand' or name.startswith('rehand.')}
    assert actual == rehand_names, actual.symmetric_difference(rehand_names)
    assert not any(name.startswith(('experiments.', 'rehand.gaze', 'rehand.kinect')) for name in modules.toc)
    models = [name.replace('\\', '/') for name in archive.toc if name.endswith('.task')]
    assert models == ['assets/hand_landmarker.task'], models
    entries = {name.replace('\\', '/'): name for name in archive.toc}
    forbidden = ('onnxruntime','rehand.hand.finger_','rehand.hand.release_guard','rehand.hand.palm_flow','rehand.ui.addons')
    assert not any(name.startswith(forbidden) for name in modules.toc)
    assert not any('.onnx' in name.lower() or 'onnxruntime' in name.lower() or 'rtmpose' in name.lower() for name in entries)
    model_sha = hashlib.sha256(archive.extract(entries['assets/hand_landmarker.task'])).hexdigest()
    assert model_sha == hashlib.sha256((ROOT/'assets/hand_landmarker.task').read_bytes()).hexdigest()
    manifest = json.loads(archive.extract(entries['runtime/scrcpy/manifest.json']).decode('utf-8'))
    for name, expected in manifest['files'].items():
        assert hashlib.sha256(archive.extract(entries['runtime/scrcpy/'+name])).hexdigest() == expected, name
    result = dict(sha256=hashlib.sha256(binary.read_bytes()).hexdigest(), bytes=binary.stat().st_size,
                  binary=str(binary.resolve().relative_to(ROOT)) if binary.resolve().is_relative_to(ROOT) else binary.name,
                  source_modules=checks, models=models)
    result['scrcpy_version'] = manifest['version']
    result['hand_model_sha256'] = model_sha
    result['experimental_runtime_absent'] = True
    result['scrcpy_files_verified'] = len(manifest['files'])
    report = Path(report) if report is not None else ROOT/'artifacts/release.json'
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(f'{len(checks)} modules match; models and bundled scrcpy verified; SHA256 {result["sha256"]}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, help='Verify a separately built EXE while the previous program is running')
    parser.add_argument('--entry', default='main.py', choices=('main.py',))
    parser.add_argument('--report', type=Path, help='Save this build verification separately from the main release')
    args = parser.parse_args()
    main(binary=args.binary,entry=args.entry,report=args.report)
