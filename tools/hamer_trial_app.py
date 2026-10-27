"""Existing reHand UI with an isolated HaMeR source; no baseline patches."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import threading

from PySide6.QtCore import QTimer
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QApplication, QComboBox, QMessageBox
from screeninfo import get_monitors
from shiboken6 import isValid

from rehand.app import select_primary_monitor
from rehand.application import ApplicationService
from rehand.clock import monotonic
from rehand.hand.cursor import ScreenRect
from rehand.mouse import MouseController
from rehand.settings import SettingsStore
from rehand.ui.common import card
from rehand.ui.main_window import MainWindow
from rehand.virtual_mouse import VirtualMouse
from tools.hamer_live_adapter import HamerLandmarker
from tools.hamer_transport import HamerProcess


ROOT = Path(__file__).resolve().parents[1]
TRIAL_HOME = Path(os.environ.get('LOCALAPPDATA',Path.home()))/'reHand'/'hamer-trial'


class StartupProgress:
    LABELS = dict(libraries='Загрузка библиотек HaMeR',architecture='Подготовка HaMeR',
                  weights='Загрузка весов HaMeR',preprocessing='Подготовка изображения',
                  cuda='Перенос HaMeR на видеокарту',warmup='Прогрев HaMeR',
                  graph='Подготовка CUDA Graph',ready='Запуск управления')
    def __init__(self):
        self.started = monotonic()
        self.stage = 'libraries'
    def update(self,message):
        self.stage = message.get('stage',self.stage)
    @property
    def label(self):
        return self.LABELS.get(self.stage,'Загрузка HaMeR')
    @property
    def seconds(self):
        return monotonic()-self.started


def default_config():
    if getattr(sys,'frozen',False):
        return Path(sys.executable).parent/'hamer-runtime.json'
    return ROOT/'artifacts/recorded-video-preparation/hamer-trial-runtime.json'


def trial_store(home=TRIAL_HOME):
    store = SettingsStore(Path(home)/'settings.json')
    if not store.path.exists():
        # Retain the known webcam ID, mapping and camera mode on first use.
        # A phone saved by the control version never becomes the first source.
        baseline = SettingsStore().load()
        store.save(replace(baseline,source='camera'))
    return store


class HamerWindow(MainWindow):
    def __init__(self,service,preferences,preference_path,*,startup=None,**options):
        self.preferences = preferences
        self.preference_path = Path(preference_path)
        self.startup = startup
        super().__init__(service,**options)
        self.setWindowTitle('reHand · HaMeR — пробная сборка')
        panel,content = card('HaMeR',compact=True)
        self.hand_selector = QComboBox()
        self.hand_selector.addItem('Правая рука',True)
        self.hand_selector.addItem('Левая рука',False)
        self.hand_selector.setCurrentIndex(0 if preferences['right'] else 1)
        self.hand_selector.currentIndexChanged.connect(self.change_hand)
        content.addWidget(self.hand_selector)
        self.settings_page.layout().insertWidget(0,panel)

    def change_hand(self):
        self.service.pause()
        self.preferences['right'] = self.hand_selector.currentData()
        self.preference_path.parent.mkdir(parents=True,exist_ok=True)
        self.preference_path.write_text(json.dumps(self.preferences),'utf8')
        if self.service.pipeline is not None:
            self.service.pipeline.landmarker.set_hand(self.preferences['right'])

    def refresh_state(self):
        if self.isMinimized():
            return
        super().refresh_state()
        state = self.service.latest()
        if hasattr(self,'hand_selector'):
            self.hand_selector.setEnabled(self.service.pipeline is not None)
        if state.error:
            self.notice.setText(state.error)
            self.notice.show()
        pipeline = self.service.pipeline
        if pipeline is None and not state.ready and not state.error and self.startup is not None:
            self.status.setText('Загрузка HaMeR')
            self.control_page.gesture_status.setText('Подготовка распознавания')
            self.control_page.metrics.setText(f'{self.startup.label} · {self.startup.seconds:.0f} с')
            return
        profile = pipeline.landmarker.last_profile if pipeline is not None else {}
        age = f'{state.observation_age_ms:.0f} мс' if state.observation_age_ms is not None else '—'
        self.control_page.metrics.setText(
            f'Видео {state.camera_fps:.0f} FPS   ·   HaMeR {state.model_fps:.0f} FPS   ·   Данные {age}')
        self.control_page.metrics.setToolTip(
            f'Источник точек: HaMeR\nMediaPipe: только область руки\n'
            f'Поиск руки: {profile.get("detector_ms",0):.1f} мс\n'
            f'Подготовка: {profile.get("preparation_ms",0):.1f} мс\n'
            f'Сеть: {profile.get("inference_ms",0):.1f} мс\n'
            f'Обработка: {profile.get("total_ms",0):.1f} мс')


def self_check(config_path,result_path,window):
    """Real CUDA/IPC and Qt, explicitly without camera and OS mouse input."""
    import cv2
    import numpy as np
    from tools.hamer_live_adapter import projected_hand
    config = json.loads(config_path.read_text('utf-8-sig'))
    sample = config['self_check_sample']
    image = cv2.imdecode(np.fromfile(sample['image'],np.uint8),cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(sample['image'])
    process = HamerProcess(config_path,Path(result_path).with_suffix('.worker.log'))
    try:
        response = process.infer(image,sample['box'],True)
        width = image.shape[1]
        box = sample['box']
        mirrored_box = [width-1-box[2],box[1],width-1-box[0],box[3]]
        mirrored = process.infer(image[:,::-1].copy(),mirrored_box,False)
        restored = np.asarray(mirrored['xy'])
        restored[:,0] = width-1-restored[:,0]
        mirror_error = float(np.linalg.norm(restored-np.asarray(response['xy']),axis=1).max())
        if mirror_error>1.:
            raise AssertionError(f'Handedness projection error: {mirror_error} px')
        hand = projected_hand(response['xy'],image.shape[1],image.shape[0],True)
        window.service.snapshot = replace(window.service.snapshot,ready=True,frame=image,frame_sequence=1,
            landmarks=tuple((p.x,p.y) for p in hand.landmarks.landmark),source_name='HaMeR · сохранённый кадр',
            source_size=(image.shape[1],image.shape[0]),tracking='TRACKED')
        window.refresh_state()
        QApplication.processEvents()
        screenshot = str(Path(result_path).with_suffix('.png'))
        window.grab().save(screenshot)
        result = dict(ok=True,camera_opened=False,os_mouse_used=False,
                      points=len(hand.landmarks.landmark),ipc=True,qt=True,
                      precision=response['precision'],inference_ms=response['inference_ms'],
                      left_right_mirror_max_error_px=mirror_error,
                      screenshot=screenshot)
    finally:
        process.close()
    Path(result_path).write_text(json.dumps(result,indent=2),'utf8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=default_config())
    parser.add_argument('--no-input',action='store_true')
    parser.add_argument('--self-check',action='store_true')
    parser.add_argument('--result',type=Path)
    args = parser.parse_args()
    application = QApplication.instance() or QApplication(sys.argv)
    application.setApplicationName('reHand HaMeR trial')
    application.setFont(QFont('Segoe UI',10))
    if not args.config.is_file():
        QMessageBox.critical(None,'reHand HaMeR',f'Не найдена конфигурация: {args.config}')
        return 1
    primary = select_primary_monitor(get_monitors())
    screen = ScreenRect(primary.x,primary.y,primary.width,primary.height)
    virtual = args.self_check or args.no_input or os.environ.get('REHAND_NO_INPUT') == '1'
    mouse = VirtualMouse(screen) if virtual else MouseController()
    store = trial_store()
    preference_path = store.path.with_name('hand.json')
    try:
        preferences = dict(right=bool(json.loads(preference_path.read_text('utf8'))['right']))
    except (OSError,ValueError,KeyError,TypeError):
        preferences = dict(right=True)
    canceled = threading.Event()
    startup = StartupProgress()
    factory = lambda:HamerLandmarker(args.config,store.path.with_name('hamer-worker.log'),
                                    right=preferences['right'],cancel_event=canceled,
                                    startup_callback=startup.update)
    service = ApplicationService(screen,mouse,store=store,model_factory=factory,visible_contact=True)
    window = HamerWindow(service,preferences,preference_path,startup=startup,register_hotkey=not args.self_check)
    window.show()
    available = application.primaryScreen().availableGeometry()
    window.resize(min(1180,available.width()),min(820,available.height()))
    application.aboutToQuit.connect(service.close)
    application.aboutToQuit.connect(canceled.set)
    try:
        if args.self_check:
            if args.result is None:
                raise ValueError('--result is required for --self-check')
            self_check(args.config,args.result,window)
            QTimer.singleShot(0,window.close)
            return application.exec()
        service.start()
        smoke_ms = os.environ.get('REHAND_UI_SMOKE_MS')
        if smoke_ms:
            QTimer.singleShot(int(smoke_ms),window.close)
        return application.exec()
    except Exception as error:
        if args.self_check and args.result:
            import traceback
            args.result.write_text(traceback.format_exc(),'utf8')
        else:
            QMessageBox.critical(window if isValid(window) else None,'reHand HaMeR',str(error))
        return 1
    finally:
        canceled.set()
        try:
            # WA_DeleteOnClose can destroy the C++ window before exec returns;
            # the Python wrapper may still exist here during final cleanup.
            if isValid(window):
                window.close()
        finally:
            service.close()
            service.wait_closed()


if __name__ == '__main__':
    raise SystemExit(main())
