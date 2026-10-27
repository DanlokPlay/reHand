"""Share the review location between packaged and ordinary Windows processes."""
import json
import os
from pathlib import Path

from .dataset import save_json

PROJECT_ROOT=Path(__file__).resolve().parents[2]
PROJECT_POINTER='.local-prepared-review.json'


def prepared_root(local_appdata=None):
    return Path(local_appdata or os.environ.get('LOCALAPPDATA',Path.home()))/'reHand'/'prepared-data'


def publish_review(report,*,project_root=PROJECT_ROOT,local_appdata=None):
    # resolve() records the real location when MSIX virtualizes AppData. A reader
    # started from Explorer must not depend on the writer's redirected namespace.
    result=dict(report)
    for name in ('dataset','pilot_session','work'):
        if result.get(name):result[name]=str(Path(result[name]).resolve())
    if 'batches' in result:result['batches']=[str(Path(p).resolve()) for p in result['batches']]
    destination=prepared_root(local_appdata)
    destination.mkdir(parents=True,exist_ok=True)
    save_json(destination/'latest.json',result)
    save_json(Path(project_root)/PROJECT_POINTER,result)
    return result


def locate_review(root=None,*,project_root=PROJECT_ROOT,local_appdata=None):
    if root is not None:
        report={}
        dataset=Path(root).resolve()
    else:
        pointers=(Path(project_root)/PROJECT_POINTER,prepared_root(local_appdata)/'latest.json')
        pointer=next((p for p in pointers if p.is_file()),None)
        if pointer is None:
            raise FileNotFoundError('Не найден указатель подготовленных кадров. '
                'Нужен файл '+str(pointers[0])+' или запуск с --root <папка набора>.')
        report=json.loads(pointer.read_text('utf8'))
        if not report.get('dataset'):raise ValueError('В указателе набора отсутствует dataset: '+str(pointer))
        dataset=Path(report['dataset']).resolve()
    if not any((dataset/'sessions').glob('*/session.json')):
        raise FileNotFoundError('Не найдены подготовленные серии: '+str(dataset))
    if report.get('pilot_session'):
        pilot=Path(report['pilot_session']).resolve()
        if not pilot.is_relative_to(dataset/'sessions') or not (pilot/'session.json').is_file():
            raise ValueError('Пробная серия отсутствует в выбранном наборе: '+str(pilot))
        report=dict(report,pilot_session=str(pilot))
    return dataset,report
