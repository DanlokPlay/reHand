"""Package the public runtime; deliberately omit separately licensed model assets."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile


def development_reason(path):
    """Exclude build/test payloads; retain runtime sources, caches and licenses."""
    parts = tuple(str(path).replace('\\', '/').rstrip('/').split('/'))
    if any(part in ('test', 'tests') for part in parts):
        return 'library_tests'
    for suffix in (('torch', 'include'), ('torch', 'share', 'cmake'),
                   ('numpy', 'core', 'include')):
        if any(parts[i:i + len(suffix)] == suffix
               for i in range(len(parts) - len(suffix) + 1)):
            return 'compilation_files'
    return None


def prune_development_files(archive_path, sevenzip):
    """Remove unused entries without decompressing/recompressing large models."""
    archive_path = Path(archive_path).resolve()
    with zipfile.ZipFile(archive_path) as archive:
        original = archive.infolist()
        removed = [entry for entry in original if development_reason(entry.filename)]
        retained = {entry.filename: (entry.CRC, entry.file_size)
                    for entry in original if not development_reason(entry.filename)}
    if not removed:
        return dict(removed_files=0, removed_unpacked_bytes=0)
    with tempfile.TemporaryDirectory(prefix='hamer-prune-', dir=archive_path.parent) as directory:
        listing = Path(directory) / 'entries.txt'
        listing.write_text('\n'.join(entry.filename for entry in removed) + '\n', 'utf8')
        subprocess.run([str(sevenzip), 'd', '-tzip', '-spd', '-scsUTF-8', '-bb0', '-bd',
                        str(archive_path), '@' + str(listing)], check=True)
    with zipfile.ZipFile(archive_path) as archive:
        remaining = archive.infolist()
        actual = {entry.filename: (entry.CRC, entry.file_size) for entry in remaining}
        if len(actual) != len(remaining) or actual != retained:
            raise ValueError('Pruning changed or removed a retained runtime entry')
    return dict(removed_files=sum(not entry.is_dir() for entry in removed),
                removed_unpacked_bytes=sum(entry.file_size for entry in removed))


def store_large_assets(archive_path, sources, sevenzip):
    """Avoid costly Deflate for large assets with less than 10% size savings."""
    archive_path = Path(archive_path).resolve()
    with zipfile.ZipFile(archive_path) as archive:
        original = archive.infolist()
        expected = {entry.filename: (entry.CRC, entry.file_size) for entry in original
                    if not entry.is_dir()}
        selected = [entry for entry in original if entry.filename in sources
                    and entry.file_size >= 16 * 1024 * 1024
                    and entry.compress_type != zipfile.ZIP_STORED
                    and entry.compress_size / entry.file_size > .90]
    if not selected:
        return dict(stored_assets=[], additional_bytes=0)
    with tempfile.TemporaryDirectory(prefix='hamer-store-', dir=archive_path.parent) as directory:
        root = Path(directory)
        listing = root / 'entries.txt'
        listing.write_text('\n'.join(entry.filename for entry in selected) + '\n', 'utf8')
        for entry in selected:
            relative = Path(entry.filename)
            if relative.is_absolute() or '..' in relative.parts:
                raise ValueError('Invalid asset archive path')
            source = Path(sources[entry.filename]).resolve()
            if source.stat().st_size != entry.file_size:
                raise ValueError('Asset size mismatch: ' + entry.filename)
            destination = root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(source, destination)
            except OSError:
                shutil.copy2(source, destination)
        subprocess.run([str(sevenzip), 'd', '-tzip', '-spd', '-scsUTF-8', '-bb0', '-bd',
                        str(archive_path), '@' + str(listing)], check=True)
        subprocess.run([str(sevenzip), 'a', '-tzip', '-mx=0', '-spd', '-scsUTF-8',
                        '-bb0', '-bd', str(archive_path), '@' + str(listing)], cwd=root, check=True)
    with zipfile.ZipFile(archive_path) as archive:
        entries = archive.infolist()
        actual = {entry.filename: (entry.CRC, entry.file_size) for entry in entries
                  if not entry.is_dir()}
        if len({entry.filename for entry in entries}) != len(entries) or actual != expected:
            raise ValueError('Storing large assets changed the runtime payload')
        if any(archive.getinfo(entry.filename).compress_type != zipfile.ZIP_STORED
               for entry in selected):
            raise ValueError('Large asset was not stored without compression')
    return dict(stored_assets=[entry.filename for entry in selected],
                additional_bytes=sum(entry.file_size - entry.compress_size for entry in selected))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle',type=Path,required=True)
    parser.add_argument('--zip',type=Path,required=True)
    parser.add_argument('--manifest',type=Path,required=True)
    args=parser.parse_args()
    bundle=args.bundle.resolve()
    if args.zip.exists():
        raise ValueError('Refusing to overwrite an existing public archive')
    files=[]
    for path in sorted(bundle.rglob('*')):
        if not path.is_file():continue
        relative=path.relative_to(bundle).as_posix()
        if development_reason(relative):
            continue
        if path.name.lower()=='mano_right.pkl' or path.suffix.lower()=='.ckpt':
            raise ValueError('Restricted/private model asset in bundle: '+relative)
        if relative=='data/mano_mean_params.npz' or '.pyc.' in path.name:
            continue
        files.append((path,relative))
    args.zip.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(args.zip,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as archive:
        for path,relative in files:
            method=zipfile.ZIP_STORED if path.suffix.lower()=='.exe' else zipfile.ZIP_DEFLATED
            archive.write(path,'reHand-HaMeR/'+relative,compress_type=method)
    with zipfile.ZipFile(args.zip) as archive:
        bad=archive.testzip()
        if bad:raise ValueError('Archive CRC failed: '+bad)
    digest=hashlib.sha256()
    with args.zip.open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):digest.update(block)
    manifest=json.loads(args.manifest.read_text('utf8'))
    manifest[args.zip.name]=dict(bytes=args.zip.stat().st_size,sha256=digest.hexdigest())
    args.manifest.write_text(json.dumps(manifest,indent=2)+'\n','utf8')
    print(json.dumps(dict(file=str(args.zip),files=len(files),unpacked_bytes=sum(p.stat().st_size for p,_ in files),**manifest[args.zip.name]),indent=2),flush=True)


if __name__=='__main__':main()
