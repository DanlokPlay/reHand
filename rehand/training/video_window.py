"""Camera/Android recording with live MediaPipe, and no operating-system input."""
from dataclasses import asdict,replace
import os
from pathlib import Path
import sys

from PySide6.QtCore import QTimer,Qt
from PySide6.QtGui import QFont,QKeySequence,QShortcut
from PySide6.QtWidgets import (QApplication,QWidget,QVBoxLayout,QHBoxLayout,QPushButton,
                               QLabel,QComboBox,QDialog,QScrollArea)

from ..application import ApplicationService
from ..camera.framing import FULL_FRAME
from ..camera.history import ModeHistory
from ..hand.cursor import ScreenRect
from ..settings import SettingsStore,DEFAULT_PATH
from ..sources import SourceManager
from ..ui.style import STYLE
from ..ui.common import CheckBox
from ..ui.widgets import VideoWidget
from ..virtual_mouse import VirtualMouse
from .video_recorder import VideoRecording
from .video_sources import RecordingSources

PROJECT_ROOT=Path(sys.executable).resolve().parent.parent if getattr(sys,'frozen',False) else Path(__file__).resolve().parents[2]
DEFAULT_RECORDINGS=Path(os.environ.get('REHAND_RECORDINGS',PROJECT_ROOT.parent/(PROJECT_ROOT.name+'-lab')/'recordings'))


class VideoRecordingWindow(QWidget):
    def __init__(self,service,sources,root=DEFAULT_RECORDINGS,*,recorder_factory=VideoRecording):
        super().__init__()
        self.service,self.sources,self.root=service,sources,Path(root)
        self.root.mkdir(parents=True,exist_ok=True)
        self.recorder_factory=recorder_factory
        self.recording=None
        self._finished_recording=None
        self._was_ready=False
        self.setWindowTitle('reHand · Запись видео для обучения')
        self.setStyleSheet(STYLE)
        self.resize(1160,800)
        self.setMinimumSize(760,550)
        layout=QVBoxLayout(self);layout.setContentsMargins(16,14,16,14);layout.setSpacing(10)
        header=QHBoxLayout()
        self.camera_button=QPushButton('Камера / Телефон')
        self.camera_button.clicked.connect(self.camera);header.addWidget(self.camera_button)
        self.role=QComboBox()
        for title,value in [('Обучение','train'),('Проверка','val'),('Тест','test')]:self.role.addItem(title,value)
        header.addWidget(self.role)
        self.record_button=QPushButton('Записать');self.record_button.setObjectName('primary')
        self.record_button.clicked.connect(self.toggle_recording);header.addWidget(self.record_button)
        self.mark_button=QPushButton('Отметить сбой · Пробел')
        self.mark_button.clicked.connect(self.mark);header.addWidget(self.mark_button)
        header.addStretch()
        self.folder_button=QPushButton('Папка записей');self.folder_button.clicked.connect(lambda:os.startfile(self.root))
        header.addWidget(self.folder_button)
        for button in (self.camera_button,self.record_button,self.mark_button,self.folder_button):
            button.setFocusPolicy(Qt.NoFocus)
        layout.addLayout(header)
        self.source=QLabel();self.source.setWordWrap(True);layout.addWidget(self.source)
        self.preview=VideoWidget();layout.addWidget(self.preview,1)
        controls=QHBoxLayout()
        self.mirror=CheckBox('Зеркальный просмотр');self.mirror.setChecked(True);controls.addWidget(self.mirror)
        controls.addStretch();self.fps=QLabel();controls.addWidget(self.fps);layout.addLayout(controls)
        self.progress=QLabel('Готово к записи');layout.addWidget(self.progress)
        self.status=QLabel();self.status.setWordWrap(True);layout.addWidget(self.status)
        hint=QLabel('Пробел — отметить ошибку скелета. В файл сохраняется чистое видео. Жесты мышью Windows не управляют.')
        hint.setWordWrap(True);layout.addWidget(hint)
        self.space=QShortcut(QKeySequence(Qt.Key_Space),self);self.space.setAutoRepeat(False)
        self.space.activated.connect(self.mark)
        self.timer=QTimer(self);self.timer.timeout.connect(self.tick);self.timer.start(20)
        self.tick()

    def toggle_recording(self):
        if self.recording is not None and self.recording.status().active:
            self.stop_recording();return
        if self.recording is not None and self.recording.status().finishing:return
        state=self.service.latest()
        if not state.ready or state.frame is None or self.sources.source_key is None:
            self.status.setText(state.error or 'Дождитесь подключения камеры.');return
        settings=self.service.settings
        metadata=dict(name=state.source_name,kind=settings.source,facing=settings.facing,
            fps=state.camera_fps,requested_phone_fps=settings.phone_fps,settings=asdict(settings),
            original_sensor_size=state.source_size,preview_mirrored=self.mirror.isChecked())
        try:
            self.recording=self.recorder_factory(self.root,self.role.currentData(),metadata,self.sources.source_key)
            self.sources.attach(self.recording)
            self._finished_recording=None
            self.status.setText('Запись началась. При ошибке скелета нажмите пробел.')
        except (OSError,ValueError,RuntimeError) as error:self.status.setText(str(error))
        self.tick()

    def stop_recording(self,reason='user',error=''):
        self.sources.detach()
        if self.recording is not None:self.recording.stop(reason,error=error)

    def mark(self):
        state=self.service.latest()
        if self.recording is not None and self.recording.mark(state.frame_timestamp,state.frame_sequence):
            self.status.setText(f'Сбой отмечен · {self.recording.status().markers}')

    def tick(self):
        state=self.service.latest()
        stale=state.observation_age_ms is not None and state.observation_age_ms>90
        display=replace(state,landmarks_predicted=stale)
        settings=replace(self.service.settings,inverse_x=self.mirror.isChecked(),skeleton=True,
                         control_area='custom',custom_area=(0.,1.,0.,1.))
        self.preview.present(display,settings)
        size=''
        if state.full_frame is not None:
            h,w=state.full_frame.shape[:2];size=f' · запись {w}×{h}'
            if state.source_size and state.source_size!=(w,h):
                size+=f' · камера {state.source_size[0]}×{state.source_size[1]}'
        self.source.setText((state.source_name or state.stage)+size)
        hand='нет свежих точек' if not state.landmarks or stale else 'рука видна'
        self.fps.setText(f'Камера {state.camera_fps:.0f} FPS · MediaPipe {state.model_fps:.0f} FPS · {hand}')
        status=self.recording.status() if self.recording is not None else None
        if status and status.active and not state.ready:
            self.stop_recording('source_lost',state.error or 'Камера отключилась. Запись завершена.')
            status=self.recording.status()
        busy=status is not None and (status.active or status.finishing)
        self.camera_button.setEnabled(not busy);self.role.setEnabled(not busy)
        self.record_button.setEnabled(bool(status and status.active) or bool(state.ready and not (status and status.finishing)))
        self.record_button.setText('Стоп' if status and status.active else 'Сохраняем…' if status and status.finishing else 'Записать')
        self.mark_button.setEnabled(bool(status and status.active))
        if status:
            seconds=int(status.duration)
            self.progress.setText(f'{seconds//60:02d}:{seconds%60:02d} · '
                f'{status.written} кадров · запись {status.fps:.1f} FPS · '
                f'пропущено: очередь {status.dropped}, источник {status.upstream_skipped} · меток {status.markers}')
            if not status.active and not status.finishing and self._finished_recording is not self.recording:
                self.sources.detach();self._finished_recording=self.recording
                self.status.setText(status.error or ('Сохранено: '+str(status.folder) if status.written else
                                                    'Кадры не получены. Проверьте подключение и повторите запись.'))
        elif state.error:self.status.setText(state.error)
        elif not state.ready:self.status.setText(state.stage)
        elif not self._was_ready:self.status.setText('Камера готова. Выберите назначение серии и нажмите «Записать».')
        self._was_ready=state.ready

    def camera(self):
        if self.recording is not None and (self.recording.status().active or self.recording.status().finishing):return
        from ..ui.camera_page import CameraPage
        self.service.begin_configuration()
        dialog=QDialog(self);dialog.setWindowTitle('Камера / Телефон');dialog.resize(760,740)
        available=QApplication.primaryScreen().availableGeometry()
        dialog.resize(min(dialog.width(),available.width()),min(dialog.height(),available.height()))
        layout=QVBoxLayout(dialog);page=CameraPage(self.service)
        scroll=QScrollArea();scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff);scroll.setWidget(page)
        layout.addWidget(scroll,1)
        help=QLabel('Android: подключите USB, разрешите отладку и выберите «Телефон Android». Для 60 FPS выберите подходящий режим камеры.')
        help.setWordWrap(True);layout.addWidget(help)
        done=QPushButton('Готово');done.clicked.connect(dialog.accept);layout.addWidget(done)
        timer=QTimer(dialog);timer.timeout.connect(lambda:page.present(self.service.latest()));timer.start(100)
        try:dialog.exec()
        finally:
            timer.stop();page.close_editor();page.cancel_draft();self.service.end_configuration()

    def closeEvent(self,event):
        self.timer.stop();self.stop_recording('window_closed');self.service.close();event.accept()


def run():
    if '--record-video-smoke' in sys.argv:
        from .video_smoke import check
        check();return 0
    app=QApplication.instance() or QApplication(sys.argv);app.setFont(QFont('Segoe UI',10))
    store=SettingsStore(DEFAULT_PATH.with_name('video-record-settings.json'))
    if not store.path.exists():
        store.save(replace(SettingsStore().load(),source='camera',skeleton=True,
                           phone_front_region=FULL_FRAME,phone_back_region=FULL_FRAME))
    geometry=app.primaryScreen().geometry();screen=ScreenRect(geometry.x(),geometry.y(),geometry.width(),geometry.height())
    sources=RecordingSources(SourceManager(ModeHistory(store.path.with_name('video-camera-modes.json'))))
    service=ApplicationService(screen,VirtualMouse(screen),store=store,sources=sources,visible_contact=True)
    window=VideoRecordingWindow(service,sources);window.show()
    available=app.primaryScreen().availableGeometry()
    window.resize(min(1160,available.width()),min(800,available.height()))
    service.start()
    try:return app.exec()
    finally:
        window.stop_recording('application_closed');service.close();service.wait_closed()
        if window.recording is not None:window.recording.wait()
