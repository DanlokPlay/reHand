"""Launch the portable HaMeR bundle. Python is bundled.

Complete local bundles use included assets without network or a setup wizard.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import threading
import traceback
import urllib.request
import webbrowser

ROOT = Path(__file__).resolve().parent
HOME = Path(os.environ.get('LOCALAPPDATA', Path.home()))/'reHand'/'hamer-trial'
WEIGHTS_URL = 'https://huggingface.co/spaces/geopavlakos/HaMeR/resolve/main/_DATA/hamer_ckpts/checkpoints/hamer.ckpt'
WEIGHTS_SHA = 'e5cc06f294d88a92dee24e603480aab04de532b49f0e08200804ee7d90e16f53'
MEAN_URL = 'https://huggingface.co/spaces/geopavlakos/HaMeR/resolve/main/_DATA/data/mano_mean_params.npz'
MEAN_SHA = 'efc0ec58e4a5cef78f3abfb4e8f91623b8950be9eff8b8e0dbb0d036ebc63988'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def download(url, destination, expected, update):
    destination = Path(destination)
    if destination.is_file() and digest(destination)==expected:
        return destination
    part = destination.with_suffix(destination.suffix+'.part')
    offset = part.stat().st_size if part.exists() else 0
    headers = {'User-Agent':'reHand-setup/2026.10.27'}
    if offset:
        headers['Range'] = 'bytes='+str(offset)+'-'
    with urllib.request.urlopen(urllib.request.Request(url,headers=headers),timeout=60) as response:
        if response.status != 206:
            offset = 0
        total = offset+int(response.headers.get('Content-Length',0))
        with part.open('ab' if offset else 'wb') as stream:
            count = offset
            while True:
                block = response.read(1024*1024)
                if not block:
                    break
                stream.write(block); count += len(block)
                update('Загрузка весов: %.1f / %.1f ГБ'%(count/1e9,total/1e9))
    update('Проверяем целостность загрузки…')
    if digest(part) != expected:
        raise ValueError('Контрольная сумма не совпала. Сохранён .part; удалите его перед повторной загрузкой.')
    part.replace(destination)
    return destination


def configure(weights, mano, output, *, validate_weights=True):
    weights, mano = Path(weights).resolve(), Path(mano).resolve()
    if not weights.is_file() or not mano.is_file():
        raise ValueError('Укажите существующие hamer.ckpt и MANO_RIGHT.pkl.')
    if mano.name.upper() != 'MANO_RIGHT.PKL':
        raise ValueError('Для этой сборки нужен правый MANO_RIGHT.pkl.')
    if validate_weights and digest(weights) != WEIGHTS_SHA:
        raise ValueError('Выбран другой checkpoint. Нужны исходные проверенные веса HaMeR.')
    # The user's model stays private. Only its path is stored on this PC.
    config = dict(python=str(ROOT/'runtime/python/python.exe'),
                  vendor=str(ROOT/'runtime/vendor'),weights=str(weights),
                  model_config=str(ROOT/'data/model-config.yaml'),
                  mano=str(mano.parent),mean=str(ROOT/'data/mano_mean_params.npz'),
                  worker=str(ROOT/'worker/hamer_worker.py'),precision='backbone_fp16',
                  preprocessing='opencv',sdpa=True,cuda_graph=True,fast_init=True,
                  self_check_sample=dict(image=str(ROOT/'data/test-frame.png'),box=[0,0,256,256]))
    output=Path(output); output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(config,indent=2),'utf8')
    return output


def start(config, self_check=None):
    command=[str(ROOT/'bin/reHand-HaMeR.exe'),'--config',str(config)]
    if self_check:
        command += ['--self-check','--result',str(Path(self_check).resolve())]
        return subprocess.run(command,cwd=ROOT,creationflags=subprocess.CREATE_NO_WINDOW).returncode
    subprocess.Popen(command,cwd=ROOT,creationflags=subprocess.CREATE_NO_WINDOW)
    return 0


def bundled_assets():
    weights=ROOT/'data/hamer.ckpt'
    mano=ROOT/'data/mano/MANO_RIGHT.pkl'
    mean=ROOT/'data/mano_mean_params.npz'
    if all(path.is_file() for path in (weights,mano,mean)):
        return weights,mano
    return None


def wizard():
    import tkinter as tk
    from tkinter import filedialog, messagebox
    HOME.mkdir(parents=True,exist_ok=True)
    saved = HOME/'distribution-paths.json'
    defaults = dict(weights=str(ROOT/'data/hamer.ckpt'),mano='')
    if saved.exists():
        try:defaults.update(json.loads(saved.read_text('utf8')))
        except (OSError,ValueError):pass
    window=tk.Tk(); window.title('reHand · Подготовка HaMeR'); window.geometry('680x450')
    window.configure(bg='#111a21'); window.resizable(False,False)
    font=('Segoe UI',10); title=('Segoe UI',21,'bold')
    def label(text,**options):
        widget=tk.Label(window,text=text,bg='#111a21',fg='#e8f0ee',font=font,anchor='w',justify='left',**options)
        widget.pack(fill='x',padx=26,pady=6); return widget
    tk.Label(window,text='Первый запуск HaMeR',font=title,bg='#111a21',fg='#e8f0ee').pack(anchor='w',padx=26,pady=(24,8))
    label('Среда Python и библиотеки уже в комплекте. Нужна видеокарта NVIDIA.\nВеса HaMeR — около 2,7 ГБ; при необходимости загрузим их у автора.')
    mano=tk.StringVar(value=defaults['mano']); weights=tk.StringVar(value=defaults['weights'])
    label('1. MANO_RIGHT.pkl, полученный вами у авторов модели')
    row=tk.Frame(window,bg='#111a21'); row.pack(fill='x',padx=26)
    tk.Entry(row,textvariable=mano,font=font,width=60).pack(side='left',fill='x',expand=True)
    tk.Button(row,text='Выбрать…',command=lambda:mano.set(filedialog.askopenfilename(filetypes=[('MANO_RIGHT.pkl','*.pkl')]) or mano.get())).pack(side='right',padx=(8,0))
    link=tk.Label(window,text='Официальный MANO: регистрация и условия использования ↗',font=font,fg='#72d7b1',bg='#111a21',cursor='hand2')
    link.pack(anchor='w',padx=26,pady=8);link.bind('<Button-1>',lambda e:webbrowser.open('https://mano.is.tue.mpg.de/'))
    label('2. Веса HaMeR — можно указать уже скачанный hamer.ckpt')
    row=tk.Frame(window,bg='#111a21');row.pack(fill='x',padx=26)
    tk.Entry(row,textvariable=weights,font=font,width=60).pack(side='left',fill='x',expand=True)
    tk.Button(row,text='Выбрать…',command=lambda:weights.set(filedialog.askopenfilename(filetypes=[('HaMeR checkpoint','*.ckpt')]) or weights.get())).pack(side='right',padx=(8,0))
    status=label('Укажите недостающие файлы модели. При запуске приложения откроется камера.')
    events=queue.Queue(); running=[False]
    button=tk.Button(window,text='Подготовить и запустить',font=('Segoe UI',11,'bold'),bg='#74ddb2',fg='#10251c',relief='flat',padx=18,pady=11)
    button.pack(anchor='w',padx=26,pady=18)
    def prepare():
        if not Path(mano.get()).is_file():
            messagebox.showerror('MANO','Сначала выберите ваш MANO_RIGHT.pkl.');return
        selected_weights,selected_mano=weights.get(),mano.get()
        running[0]=True;button.configure(state='disabled')
        def work():
            try:
                import torch
                if not torch.cuda.is_available():
                    raise RuntimeError('CUDA недоступна. Проверьте NVIDIA и установленный драйвер.')
                update=lambda text:events.put(('status',text))
                path=Path(selected_weights)
                if not path.is_file():
                    path=download(WEIGHTS_URL,ROOT/'data/hamer.ckpt',WEIGHTS_SHA,update)
                download(MEAN_URL,ROOT/'data/mano_mean_params.npz',MEAN_SHA,update)
                update('Проверяем веса и сохраняем настройку…')
                config=configure(path,selected_mano,HOME/'distribution-runtime.json')
                saved.write_text(json.dumps(dict(weights=str(path),mano=selected_mano)),'utf8')
                events.put(('ready',config))
            except Exception as error:
                (HOME/'distribution-setup.log').write_text(traceback.format_exc(),'utf8')
                events.put(('error',str(error)))
        threading.Thread(target=work,daemon=True).start()
    def poll():
        latest=None
        while not events.empty():
            kind,value=events.get()
            if kind=='status':latest=value
            elif kind=='error':
                running[0]=False;button.configure(state='normal');messagebox.showerror('Подготовка HaMeR',value)
            elif kind=='ready':
                start(value);window.destroy();return
        if latest:status.configure(text=latest)
        window.after(100,poll)
    button.configure(command=prepare)
    window.after(100,poll);window.mainloop()


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--configure-only',action='store_true')
    p.add_argument('--weights',type=Path)
    p.add_argument('--mano',type=Path)
    p.add_argument('--output-config',type=Path)
    p.add_argument('--self-check',type=Path)
    args=p.parse_args(argv)
    included=bundled_assets()
    if args.configure_only or args.self_check:
        weights=args.weights or (included[0] if included else None)
        mano=args.mano or (included[1] if included else None)
        if not weights or not mano:p.error('--weights and --mano required when models are not bundled')
        output=args.output_config or HOME/'distribution-runtime.json'
        configure(weights,mano,output)
        if args.self_check:return start(output,args.self_check)
        print(output);return 0
    if included:
        # The release archive has already been integrity-checked. Prefer its
        # models over stale external paths saved by an older installation.
        config=configure(*included,HOME/'distribution-runtime.json',validate_weights=False)
        return start(config)
    saved=HOME/'distribution-paths.json'
    if saved.exists():
        try:
            previous=json.loads(saved.read_text('utf8'))
            if (Path(previous['weights']).is_file() and Path(previous['mano']).is_file()
                    and (ROOT/'data/mano_mean_params.npz').is_file()):
                config=configure(previous['weights'],previous['mano'],HOME/'distribution-runtime.json',validate_weights=False)
                return start(config)
        except (OSError,ValueError,KeyError):pass
    wizard();return 0


if __name__=='__main__':
    try:
        raise SystemExit(main())
    except Exception as error:
        HOME.mkdir(parents=True,exist_ok=True)
        log=HOME/'distribution-setup.log'
        log.write_text(traceback.format_exc(),'utf8')
        import ctypes
        ctypes.windll.user32.MessageBoxW(None,str(error)+'\n\nПодробности: '+str(log),'reHand · HaMeR',0x10)
        raise SystemExit(1)
