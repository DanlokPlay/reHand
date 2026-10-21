"""Verify the packaged program against current sources, without input or cameras."""
import hashlib
import argparse
import json
import marshal
import types
from pathlib import Path

from PyInstaller.archive.readers import CArchiveReader


ROOT = Path(__file__).resolve().parents[1]


def normalized(value):
    if not isinstance(value, types.CodeType):
        return value
    return (value.co_code, tuple(normalized(item) for item in value.co_consts),
            value.co_names, value.co_varnames, value.co_freevars, value.co_cellvars,
            value.co_argcount, value.co_posonlyargcount, value.co_kwonlyargcount,
            value.co_flags, value.co_stacksize, value.co_exceptiontable)


def main(*, binary=None):
    binary = Path(binary) if binary is not None else ROOT/'dist/reHand.exe'
    archive = CArchiveReader(str(binary))
    modules = archive.open_embedded_archive('PYZ.pyz')
    checks = {}
    for path in (ROOT/'rehand').rglob('*.py'):
        parts = path.relative_to(ROOT).with_suffix('').parts
        name = '.'.join(parts[:-1] if parts[-1] == '__init__' else parts)
        checks[name] = (name in modules.toc and normalized(compile(path.read_text(encoding='utf-8'), name, 'exec'))
                        == normalized(modules.extract(name)))
    checks['main'] = (normalized(compile((ROOT/'main.py').read_text(encoding='utf-8'), 'main', 'exec'))
                      == normalized(marshal.loads(archive.extract('main'))))
    assert all(checks.values()), checks
    actual = {name for name in modules.toc if name == 'rehand' or name.startswith('rehand.')}
    assert actual == set(checks)-{'main'}, actual.symmetric_difference(set(checks)-{'main'})
    assert not any(name.startswith(('experiments.', 'rehand.gaze', 'rehand.kinect')) for name in modules.toc)
    models = [name.replace('\\', '/') for name in archive.toc if name.endswith('.task')]
    assert models == ['assets/hand_landmarker.task'], models
    entries = {name.replace('\\', '/'): name for name in archive.toc}
    refiner_model = 'assets/rtmpose_hand5.onnx'
    metadata = json.loads(archive.extract(entries['assets/rtmpose_hand5.json']).decode('utf-8'))
    assert hashlib.sha256(archive.extract(entries[refiner_model])).hexdigest() == metadata['sha256']
    assert 'onnxruntime' in modules.toc
    assert 'onnxruntime/LICENSE' in entries
    manifest = json.loads(archive.extract(entries['runtime/scrcpy/manifest.json']).decode('utf-8'))
    for name, expected in manifest['files'].items():
        assert hashlib.sha256(archive.extract(entries['runtime/scrcpy/'+name])).hexdigest() == expected, name
    result = dict(sha256=hashlib.sha256(binary.read_bytes()).hexdigest(), bytes=binary.stat().st_size,
                  binary=str(binary.resolve().relative_to(ROOT)) if binary.resolve().is_relative_to(ROOT) else binary.name,
                  source_modules=checks, models=models)
    result['scrcpy_version'] = manifest['version']
    result['refiner_model_sha256'] = metadata['sha256']
    result['scrcpy_files_verified'] = len(manifest['files'])
    report = ROOT/'artifacts/release.json'
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(f'{len(checks)} modules match; models and bundled scrcpy verified; SHA256 {result["sha256"]}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, help='Verify a separately built EXE while the previous program is running')
    args = parser.parse_args()
    main(binary=args.binary)
