"""Build a self-contained Python/CUDA runtime; never redistribute MANO/weights."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess

from package_hamer_distribution import development_reason


ROOT=Path(__file__).resolve().parents[1]


def ignore(directory,names):
    return [n for n in names if n=='__pycache__' or n.endswith(('.pyc','.pyo','.pth','.egg-link'))
            or n=='direct_url.json' or development_reason(Path(directory)/n)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--imports',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    target=args.out.resolve()
    if target.exists():raise ValueError('Refusing to overwrite existing bundle')
    target.mkdir(parents=True)
    trace=json.loads(args.imports.read_text('utf8'))
    python=target/'runtime/python'; python.mkdir(parents=True)
    base=Path(trace['base_prefix'])
    for name in ('python.exe','pythonw.exe','python3.dll','python39.dll','vcruntime140.dll','vcruntime140_1.dll','LICENSE.txt'):
        shutil.copy2(base/name,python/name)
    for name in ('DLLs','tcl'):
        shutil.copytree(base/name,python/name,ignore=ignore)
    shutil.copytree(base/'Lib',python/'Lib',ignore=lambda d,n:ignore(d,n)+(['site-packages'] if Path(d)==base/'Lib' else []))
    site=python/'Lib/site-packages'; site.mkdir(exist_ok=True)
    for name,source in trace['packages'].items():
        source=Path(source)
        if source.is_dir():shutil.copytree(source,site/name,ignore=ignore)
        else:shutil.copy2(source,site/name)
    (python/'python39._pth').write_text('\n'.join(['.','DLLs','Lib','Lib/site-packages',
        'Lib/site-packages/win32','Lib/site-packages/win32/lib','Lib/site-packages/Pythonwin',
        '../../worker','import site'])+'\n','ascii')
    config=json.loads((ROOT/'dist-hamer/hamer-runtime.json').read_text('utf8'))
    vendor=target/'runtime/vendor/hamer'; vendor.parent.mkdir(parents=True,exist_ok=True)
    shutil.copytree(Path(config['vendor'])/'hamer',vendor,ignore=ignore)
    shutil.copy2(Path(config['vendor'])/'LICENSE.md',vendor.parent/'HaMeR-LICENSE.md')
    (target/'worker').mkdir()
    for name in ('hamer_worker.py','hamer_inference.py','hamer_model_loader.py','windows_timing.py'):
        shutil.copy2(ROOT/'dist-hamer/worker'/name,target/'worker'/name)
    (target/'bin').mkdir();shutil.copy2(ROOT/'dist-hamer/reHand-HaMeR.exe',target/'bin/reHand-HaMeR.exe')
    (target/'data').mkdir();shutil.copy2(config['model_config'],target/'data/model-config.yaml')
    import cv2
    import numpy as np
    cv2.imwrite(str(target/'data/test-frame.png'),np.zeros((256,256,3),np.uint8))
    shutil.copy2(ROOT/'tools/hamer_distribution_setup.py',target/'setup_hamer.py')
    (target/'StartHaMeR.bat').write_text('@echo off\ncd /d "%~dp0"\nstart "" "%~dp0runtime\\python\\pythonw.exe" "%~dp0setup_hamer.py"\n','ascii')
    (target/'README.txt').write_text('''reHand / HaMeR — Windows x64

1. Распакуйте весь ZIP в отдельную доступную для записи папку.
2. Запустите StartHaMeR.bat. Python/CUDA-библиотеки уже в комплекте.
3. Нужна видеокарта NVIDIA с подходящим драйвером.
4. Укажите собственный MANO_RIGHT.pkl, полученный через https://mano.is.tue.mpg.de/.
   У MANO отдельная лицензия; этот файл в архив не включён.
5. Укажите ранее скачанный hamer.ckpt или дождитесь загрузки 2,7 ГБ
   с официального авторского Hugging Face. Нужны место и интернет при подготовке.
6. После подготовки запустится приложение. Оно начинает управление на паузе.
   При последующих запусках StartHaMeR.bat использует сохранённую настройку.

Переносимость относится к комплекту, а не к одному EXE из bin/.
Не удаляйте runtime, worker и data. Вместе с загруженными весами
потребуется несколько гигабайт свободного места. После настройки работа локальная.
Настройки: %LOCALAPPDATA%/reHand/hamer-trial.

HaMeR: https://github.com/geopavlakos/hamer (MIT, текст в runtime/vendor).
MANO: https://mano.is.tue.mpg.de/license.html — файл получает сам пользователь.
Лицензии библиотек сохранены в runtime/python/Lib/site-packages и рядом.
''','utf8')
    # Confirm no restricted or machine-local assets entered the release.
    assert not list(target.rglob('MANO_RIGHT.pkl'))
    assert not list(target.rglob('*.ckpt'))
    assert not list(site.glob('*.pth'))
    public=dict(python='3.9.25',torch='2.1.0+cu121',nvidia_required=True,
                mano_included=False,weights_included=False,weights_download_bytes=2689536166,
                model_weights_sha256='e5cc06f294d88a92dee24e603480aab04de532b49f0e08200804ee7d90e16f53')
    (target/'release.json').write_text(json.dumps(public,indent=2),'utf8')
    # Compile using the bundled interpreter and relative source names. The legacy
    # chumpy compatibility demo is unused and has a Python 3 syntax error.
    subprocess.run([str(python/'python.exe'),'-m','compileall','-q','-j','1',
                    '-s',str(target),'-x',r'api_compatibility\.py$',
                    str(python/'Lib'),str(vendor.parent),str(target/'worker'),
                    str(target/'setup_hamer.py')],check=True)
    print('Bundle prepared:',target,flush=True)


if __name__=='__main__':main()
