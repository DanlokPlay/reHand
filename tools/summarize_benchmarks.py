"""Aggregate saved comparison runs; publish numbers and local-only overlays."""
import argparse
import base64
import csv
import hashlib
import html
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from rehand.evaluation.metrics import distribution, replay_metrics


def read(path):
    return json.loads(Path(path).read_text('utf8'))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), 'utf8')


EDGES = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
         (5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),
         (13,17),(0,17),(17,18),(18,19),(19,20)]


def overlay(row):
    if digest(row['cache_image']) != row['image_sha']:
        raise ValueError('Gallery image differs from evaluated input')
    frame = cv2.imdecode(np.fromfile(row['cache_image'], np.uint8), cv2.IMREAD_COLOR)
    if row['xy'] is not None:
        xy = np.rint(row['xy']).astype(int)
        for a,b in EDGES:
            cv2.line(frame, tuple(xy[a]), tuple(xy[b]), (255,210,120), 2, cv2.LINE_AA)
        for i,point in enumerate(xy):
            cv2.circle(frame, tuple(point), 4, (100,240,210) if i not in (4,8) else (40,180,255), -1)
    if frame.shape[1] > 480:
        frame = cv2.resize(frame,(480,round(frame.shape[0]*480/frame.shape[1])))
    ok, encoded = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY,88])
    if not ok:
        raise ValueError('Cannot encode overlay')
    return 'data:image/jpeg;base64,'+base64.b64encode(encoded).decode('ascii')


def gallery(out, accuracy):
    sources = {b: {r['id']:r for r in accuracy[b]['contacts']} for b in accuracy}
    sections = []
    for key, first in sources['mediapipe'].items():
        second = sources['hamer'][key]
        if first['image_sha'] != second['image_sha'] or first['expected'] != second['expected']:
            raise ValueError('Accuracy runs used different examples')
        wrong = first['expected']!='uncertain' and any(r['predicted']!=first['expected'] for r in (first,second))
        columns = []
        for backend,row in (('MediaPipe', first), ('HaMeR', second)):
            columns.append(f'<div><h3>{backend}: {html.escape(row["predicted"])}</h3>'
                           f'<img alt="{backend} skeleton" src="{overlay(row)}"></div>')
        sections.append(f'<article data-wrong="{int(wrong)}"><h2>{html.escape(key)} · '
                        f'Метка пользователя: {html.escape(first["expected"])}</h2><div class="pair">'
                        +''.join(columns)+'</div></article>')
    page = '''<!doctype html><html lang="ru"><meta charset="utf-8"><title>MediaPipe / HaMeR: касание</title>
<style>body{font:16px system-ui;background:#111923;color:#e5edf8;margin:24px;max-width:1100px}h1{font-size:26px}
article{border:1px solid #405166;border-radius:10px;padding:14px;margin:18px 0}.pair{display:flex;gap:20px;flex-wrap:wrap}
img{max-width:100%;height:auto}h2{font-size:18px}h3{font-size:16px}label{display:block;padding:12px;background:#24364c}</style>
<h1>MediaPipe / HaMeR: пользовательская серия</h1><p>Одиночные изображения; одинаковый IMAGE-детектор и исходные пороги.
Это не проверка временных кликов. uncertain — модель не подтвердила раскрытие/касание; unavailable — нет допустимых точек.
Кадр с неопределённой пользовательской меткой исключён из процента точности. Личные изображения находятся только в этом локальном файле.</p>
<label><input type="checkbox" id="errors"> Показывать только несовпадения хотя бы одной модели</label>'''
    page += ''.join(sections)+'''<script>document.querySelector('#errors').onchange=e=>{
document.querySelectorAll('article').forEach(a=>a.hidden=e.target.checked&&a.dataset.wrong==='0')};</script></html>'''
    (out/'contact-review.html').write_text(page,'utf8')


def figures(summary, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels, fps, median, p95 = [], [], [], []
    for row in summary['performance']:
        labels.append(row['backend']+'\n'+row['camera'])
        fps.append(row['results_per_second'])
        median.append(row['age_ms']['median'] if row['age_ms']['median'] is not None else np.nan)
        p95.append(row['age_ms']['p95'] if row['age_ms']['p95'] is not None else np.nan)
    colors = ['#4b86c9' if 'mediapipe' in label else '#d58a28' for label in labels]
    fig, axes = plt.subplots(1,2,figsize=(10,4),layout='constrained')
    axes[0].bar(labels,fps,color=colors)
    axes[0].set_title('Частота завершённых результатов')
    axes[0].set_ylabel('Результатов / с')
    x = np.arange(len(labels))
    axes[1].bar(x-.18,median,width=.36,label='Медиана')
    axes[1].bar(x+.18,p95,width=.36,label='P95')
    axes[1].set_xticks(x,labels); axes[1].set_ylabel('Возраст точек, мс')
    axes[1].axhline(90,color='#ac3434',linestyle='--',label='Порог ввода 90 мс')
    axes[1].legend(fontsize=8); axes[1].set_title('Сохранённое видео; три прогона')
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
    fig.savefig(out/'comparison-performance.svg'); plt.close(fig)
    fig, axes = plt.subplots(1,2,figsize=(10,3),layout='constrained')
    for ax,backend in zip(axes,('mediapipe','hamer')):
        d=summary['accuracy'][backend]['contact']
        matrix=np.array([[d['confusion_rows_expected'][truth][pred] for pred in d['columns']]
                         for truth in ('open','closed')])
        ax.imshow(matrix,cmap='Blues',vmin=0,vmax=34)
        ax.set_xticks(range(4),['Разомкнуты','Сомкнуты','Неуверенно','Недоступно'],fontsize=8)
        ax.set_yticks(range(2),['Разомкнуты','Сомкнуты']); ax.set_title(backend)
        ax.set_xlabel('Ответ алгоритма'); ax.set_ylabel('Метка пользователя')
        for y in range(2):
            for x in range(4):
                ax.text(x,y,str(matrix[y,x]),ha='center',va='center',color='white' if matrix[y,x]>18 else 'black')
    fig.savefig(out/'comparison-contact.svg'); plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--publish',type=Path,default=ROOT/'docs/verification')
    args=p.parse_args()
    manifest=read(args.folder/'manifest.json')
    replay={b:[] for b in ('mediapipe','hamer')}; accuracy={}
    excluded_warmup = dict(mediapipe=0,hamer=0)
    for run in manifest['runs']:
        data=read(run['path'])
        if run['mode']=='replay':
            for clip in data['clips']:
                # Original raw logs retain the last preflight packet. Its
                # source_s is negative: it belongs to reacquisition, not the
                # timed source stream. Recompute all aggregates from samples.
                kept = [s for s in clip['samples'] if s['source_s']>=0]
                excluded_warmup[run['backend']] += len(clip['samples'])-len(kept)
                clip['samples'] = kept
                clip.update(replay_metrics(kept,clip['source_seconds']))
            replay[run['backend']].append(data)
        else: accuracy[run['backend']]=data
    if any(len(v)!=manifest['repetitions'] for v in replay.values()) or len(accuracy)!=2:
        raise ValueError('Comparison is incomplete')
    summary=dict(environment=manifest['environment'],repetitions=manifest['repetitions'],
                 excluded_preflight_packets=excluded_warmup,
                 measured_source_sha256=manifest.get('source_sha256',{}),
                 input_sha256={k:v['sha256'] for k,v in manifest['inputs'].items()},
                 performance=[],resources={},accuracy={b:{k:v for k,v in d.items()
                     if k in ('contact','pose_by_camera','pose_provenance','detector_mode')} for b,d in accuracy.items()})
    for backend,runs in replay.items():
        ready=[r['ready_resources'][0] for r in runs]
        summary['resources'][backend]=dict(model_constructor_seconds=distribution([r['model_constructor_seconds'] for r in runs]),
            ready_tree_rss_mib=distribution([r['tree_rss_mib'] for r in ready]),
            ready_device_vram_mib=distribution([r['device_vram_mib'] for r in ready if r['device_vram_mib'] is not None]),
            before_init_device_vram_mib=distribution([r['resources'][0]['device_vram_mib'] for r in runs
                                                    if r['resources'][0]['device_vram_mib'] is not None]))
        for camera in ('webcam','phone'):
            clips=[c for r in runs for c in r['clips'] if c['camera']==camera]
            samples=[s for c in clips for s in c['samples']]
            duration=sum(c['source_seconds'] for c in clips)
            names={c['clip'] for c in clips}
            resources=[s for r in runs for s in r['resources'] if s['phase'] in names]
            count=sum(c['results'] for c in clips)
            summary['performance'].append(dict(backend=backend,camera=camera,clips=len(clips),
                results=count,hand_results=sum(c['hand_results'] for c in clips),source_seconds=duration,
                source_frames=sum(c['source_frames'] for c in clips),
                results_per_second=count/duration,
                per_run_results_per_second=[sum(c['results'] for c in r['clips'] if c['camera']==camera)/
                    sum(c['source_seconds'] for c in r['clips'] if c['camera']==camera) for r in runs],
                age_ms=distribution([s['age_ms'] for s in samples if s['hands']]),
                fresh_result_fraction=sum(c['hand_results_within_90ms'] for c in clips)/sum(c['hand_results'] for c in clips)
                                      if any(c['hand_results'] for c in clips) else None,
                fresh_hand_time_fraction=sum(c['fresh_hand_time_fraction']*c['source_seconds'] for c in clips)/duration,
                longest_without_fresh_hand_ms=max(c['longest_without_fresh_hand_ms'] for c in clips),
                no_hand_results=sum(c['no_hand_results'] for c in clips),
                cpu_percent_one_core=sum(c['cpu_percent_one_core']*c['source_seconds'] for c in clips)/duration,
                reacquisition_seconds=distribution([c['reacquisition_seconds'] for c in clips]),
                tree_rss_mib=distribution([s['tree_rss_mib'] for s in resources]),
                device_vram_mib=distribution([s['device_vram_mib'] for s in resources if s['device_vram_mib'] is not None])))
    config=read(manifest['inputs']['config']['path'])
    summary['assets_sha256']=dict(hamer_weights=digest(config['weights']),
                                  mediapipe=digest(ROOT/'assets/hand_landmarker.task'))
    summary['evaluated_source_sha256']={str(p.relative_to(ROOT)):digest(p) for p in
        [ROOT/'tools/benchmark_models.py',ROOT/'tools/hamer_inference.py',ROOT/'tools/hamer_live_adapter.py',
         ROOT/'tools/hamer_model_loader.py',ROOT/'tools/hamer_transport.py',ROOT/'rehand/hand/landmarker.py',
         ROOT/'rehand/hand/simple_pipeline.py',ROOT/'rehand/hand/gestures.py',ROOT/'rehand/hand/runtime.py',
         ROOT/'rehand/evaluation/metrics.py']}
    save(args.folder/'summary.json',summary)
    args.publish.mkdir(parents=True,exist_ok=True)
    save(args.publish/'comparison-2026-10-23.json',summary)
    with (args.publish/'comparison-2026-10-23.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f); writer.writerow(['backend','camera','results_per_second','age_median_ms','age_p95_ms',
                                               'fresh_results_fraction','fresh_hand_time_fraction','cpu_percent_one_core'])
        for r in summary['performance']:
            writer.writerow([r['backend'],r['camera'],r['results_per_second'],r['age_ms']['median'],r['age_ms']['p95'],
                             r['fresh_result_fraction'],r['fresh_hand_time_fraction'],r['cpu_percent_one_core']])
    gallery(args.folder,accuracy)
    figures(summary,args.publish)
    print(json.dumps({k:v for k,v in summary.items() if k not in ('evaluated_source_sha256','input_sha256')},
                     indent=2,ensure_ascii=False))


if __name__=='__main__':main()
