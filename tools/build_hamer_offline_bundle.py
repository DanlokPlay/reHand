"""Build a complete local/educational bundle using the user's existing assets.

MANO has separate terms. This tool creates local files and does not publish them.
Unchanged runtime ZIP entries are copied by 7-Zip without recompression.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import urllib.request
import zipfile

from hamer_distribution_setup import WEIGHTS_SHA,MEAN_SHA,digest
from package_hamer_distribution import prune_development_files,store_large_assets

ROOT=Path(__file__).resolve().parents[1]
README='''reHand / HaMeR — полный локальный учебный комплект, Windows x64

1. Распакуйте ВЕСЬ ZIP в отдельную папку.
2. Запустите StartHaMeR.bat. Установка Python и скачивание моделей не нужны.
3. Нужна совместимая видеокарта NVIDIA с установленным драйвером.
4. Дождитесь подготовки HaMeR. Самый первый запуск может занять больше минуты.
5. Программа запускается на паузе. Сначала проверьте жесты, затем включите управление.

В комплекте: EXE, Python, Torch/CUDA, HaMeR, hamer.ckpt,
MANO_RIGHT.pkl и mano_mean_params.npz. Не удаляйте runtime, worker и data.
Данные модели используются из data/, пути пересчитываются при переносе папки.
Интернет для запуска не требуется. После распаковки комплект занимает около 8,1 ГБ.
Для хранения ZIP вместе с распакованной программой предусмотрите около 15 ГБ.
Настройки: %LOCALAPPDATA%/reHand/hamer-trial.

Это локальная сборка из уже имеющихся у пользователя файлов для учебной работы.
Включение MANO не меняет его лицензию и не предоставляет разрешение на передачу.
Учебное использование и распространение — разные положения лицензии MANO.
Условия MANO: licenses/MANO-license.html и https://mano.is.tue.mpg.de/license.html.
HaMeR: MIT, runtime/vendor/HaMeR-LICENSE.md, https://github.com/geopavlakos/hamer.
Лицензии библиотек сохранены в runtime/python/Lib/site-packages и рядом.
'''


def link_or_copy(source,target):
    target.parent.mkdir(parents=True,exist_ok=True)
    try:os.link(source,target)
    except OSError:shutil.copy2(source,target)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime-zip',type=Path,required=True)
    parser.add_argument('--runtime-folder',type=Path,required=True)
    parser.add_argument('--weights',type=Path,required=True)
    parser.add_argument('--mano',type=Path,required=True)
    parser.add_argument('--mean',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--sevenzip',type=Path,default=Path('C:/Program Files/7-Zip/7z.exe'))
    args=parser.parse_args()
    out=args.out.resolve();out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():raise ValueError('Refusing to overwrite existing archive')
    if digest(args.weights)!=WEIGHTS_SHA:raise ValueError('Checkpoint SHA-256 mismatch')
    if digest(args.mean)!=MEAN_SHA:raise ValueError('Mean parameters SHA-256 mismatch')
    if args.mano.name!='MANO_RIGHT.pkl' or not args.mano.is_file():raise ValueError('MANO_RIGHT.pkl required')
    print('Model assets verified; preparing complete local ZIP',flush=True)
    shutil.copy2(args.runtime_zip,out)
    with tempfile.TemporaryDirectory(prefix='hamer-offline-',dir=out.parent) as temporary:
        # The temporary cleanup is confined to this freshly created directory.
        temp=Path(temporary).resolve()
        assert temp.parent==out.parent and temp.name.startswith('hamer-offline-')
        bundle=temp/'reHand-HaMeR';bundle.mkdir()
        for relative,source in (
            ('data/hamer.ckpt',args.weights),('data/mano/MANO_RIGHT.pkl',args.mano),
            ('data/mano_mean_params.npz',args.mean)):
            link_or_copy(source,bundle/relative)
        shutil.copy2(ROOT/'tools/hamer_distribution_setup.py',bundle/'setup_hamer.py')
        (bundle/'README.txt').write_text(README,'utf8')
        release=json.loads((args.runtime_folder/'release.json').read_text('utf8'))
        release.update(mano_included=True,weights_included=True,mean_parameters_included=True,
                       weights_download_bytes=0,offline_ready=True,purpose='local_educational',
                       mano_license='licenses/MANO-license.html')
        (bundle/'release.json').write_text(json.dumps(release,indent=2)+'\n','utf8')
        licenses=bundle/'licenses';licenses.mkdir()
        with urllib.request.urlopen('https://mano.is.tue.mpg.de/license.html',timeout=30) as response:
            (licenses/'MANO-license.html').write_bytes(response.read())
        subprocess.run([str(args.runtime_folder/'runtime/python/python.exe'),'-m','compileall','-q',
                        '-s',str(bundle),str(bundle/'setup_hamer.py')],check=True)
        subprocess.run([str(args.sevenzip),'u','-tzip','-mx=1','-mmt=4','-bb0','-bd',str(out),
                        'reHand-HaMeR'],cwd=temp,check=True)
    cleanup=prune_development_files(out,args.sevenzip)
    print('Removed development payload:',json.dumps(cleanup),flush=True)
    storage=store_large_assets(out,{
        'reHand-HaMeR/data/hamer.ckpt':args.weights,
        'reHand-HaMeR/bin/reHand-HaMeR.exe':args.runtime_folder/'bin/reHand-HaMeR.exe',
    },args.sevenzip)
    print('Stored large assets without Deflate:',json.dumps(storage),flush=True)
    print('Checking every archive entry',flush=True)
    subprocess.run([str(args.sevenzip),'t','-bb0','-bd',str(out)],check=True)
    with zipfile.ZipFile(out) as archive:
        names=archive.namelist()
        assert len(names)==len(set(names)),'Duplicate ZIP entries'
        for name in ('hamer.ckpt','mano/MANO_RIGHT.pkl','mano_mean_params.npz'):
            assert 'reHand-HaMeR/data/'+name in names
        info=dict(files=sum(not x.is_dir() for x in archive.infolist()),archive_entries=len(names),
                  unpacked_bytes=sum(x.file_size for x in archive.infolist()))
    result=dict(file=str(out),bytes=out.stat().st_size,sha256=digest(out),**info,**cleanup,**storage)
    out.with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n','utf8')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
