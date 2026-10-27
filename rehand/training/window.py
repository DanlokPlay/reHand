"""Explicit local capture and manual review; always uses VirtualMouse."""
import os
from pathlib import Path
import sys
from dataclasses import replace

import cv2
import numpy as np
from PySide6.QtCore import Qt,QTimer,QRectF,QPointF,Signal
from PySide6.QtGui import QImage,QPainter,QPen,QColor,QShortcut,QKeySequence,QFont
from PySide6.QtWidgets import (QApplication,QWidget,QVBoxLayout,QHBoxLayout,QLabel,QComboBox,
                               QPushButton,QCheckBox,QSlider,QDialog,QProgressBar)

from ..clock import monotonic
from ..hand.cursor import ScreenRect
from ..application import ApplicationService
from ..settings import SettingsStore
from ..virtual_mouse import VirtualMouse
from ..ui.style import STYLE
from .dataset import DatasetSession,PHASES,JOINTS,export_verified
from .recorder import DataRecorder,CaptureOnlyModel

DEFAULT_ROOT = Path(os.environ.get('LOCALAPPDATA',Path.home()))/'reHand'/'training-data'
CONNECTIONS = [(0,b) for b in (1,5,9,13,17)]+[(b+j,b+j+1) for b in (1,5,9,13,17) for j in range(3)]


class AnnotationCanvas(QWidget):
    changed = Signal()
    selected = Signal(int)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(520,330)
        self.image = QImage()
        self.points = [[0.,0.,0] for _ in range(21)]
        self.joint = 0
        self.editable = False
        self.dragging = False

    def set_image(self,image,points=None):
        h,w = image.shape[:2]
        self.image = QImage(image.data,w,h,image.strides[0],QImage.Format_BGR888).copy()
        if points is not None: self.points = [list(p) for p in points]
        self.update()

    def image_rect(self):
        if self.image.isNull(): return QRectF()
        scale = min(self.width()/self.image.width(),self.height()/self.image.height())
        w,h = self.image.width()*scale,self.image.height()*scale
        return QRectF((self.width()-w)/2,(self.height()-h)/2,w,h)

    def paintEvent(self,event):
        painter = QPainter(self)
        painter.fillRect(self.rect(),QColor('#121820'))
        if self.image.isNull(): return
        rect = self.image_rect()
        painter.drawImage(rect,self.image)
        if not self.editable: return
        def point(p): return QPointF(rect.x()+p[0]/self.image.width()*rect.width(),rect.y()+p[1]/self.image.height()*rect.height())
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(QPen(QColor('#9abbea'),1))
        for a,b in CONNECTIONS:
            if self.points[a][2] and self.points[b][2]: painter.drawLine(point(self.points[a]),point(self.points[b]))
        for i,p in enumerate(self.points):
            if not p[2]: continue
            painter.setBrush(QColor('#ffc87e') if i==self.joint else QColor('#8ee4c0'))
            painter.drawEllipse(point(p),5,5)
            painter.drawText(point(p)+QPointF(6,-5),str(i))

    def coordinate(self,event):
        rect = self.image_rect()
        if self.image.isNull() or not rect.contains(event.position()): return None
        return [(event.position().x()-rect.x())*self.image.width()/rect.width(),
                (event.position().y()-rect.y())*self.image.height()/rect.height()]

    def mousePressEvent(self,event):
        if not self.editable: return
        xy = self.coordinate(event)
        if xy is None: return
        scale = self.image_rect().width()/self.image.width()
        distances = [np.linalg.norm(np.array(p[:2])-xy)*scale for p in self.points]
        nearest = int(np.argmin(distances))
        if distances[nearest]<16:
            self.joint = nearest
            self.selected.emit(nearest)
        if event.button()==Qt.RightButton:
            self.points[self.joint][2] = 0 if self.points[self.joint][2] else 2
        elif event.button()==Qt.LeftButton:
            self.points[self.joint] = [*xy,2]
            self.dragging = True
        self.selected.emit(self.joint);self.changed.emit();self.update()

    def mouseMoveEvent(self,event):
        if self.dragging:
            xy = self.coordinate(event)
            if xy is not None:
                self.points[self.joint] = [*xy,2]
                self.selected.emit(self.joint);self.changed.emit();self.update()

    def mouseReleaseEvent(self,event):
        self.dragging = False


class TrainingWindow(QWidget):
    PHASE_SECONDS = 5.
    SAMPLE_INTERVAL = .4

    def __init__(self,service,root=DEFAULT_ROOT,*,review_only=False):
        super().__init__()
        self.service,self.root = service,Path(root)
        self.review_only=review_only
        self.root.mkdir(parents=True,exist_ok=True)
        self.recorder = DataRecorder()
        self.session = None
        self.recording = self.finishing = False
        self.started = self.last_capture = 0.
        self.last_sequence = -1
        self.index = 0
        self.dirty = False
        self.setWindowTitle('reHand · Запись и разметка')
        self.setStyleSheet(STYLE)
        self.resize(1100,800)
        layout = QVBoxLayout(self)
        bar = QHBoxLayout()
        self.role = QComboBox()
        for title,value in [('Обучение','train'),('Проверка','val'),('Тест','test')]: self.role.addItem(title,value)
        self.new_series_label=QLabel('Новая серия:')
        bar.addWidget(self.new_series_label);bar.addWidget(self.role)
        self.record_button = QPushButton('Записать 30 секунд')
        self.record_button.clicked.connect(self.record)
        bar.addWidget(self.record_button)
        self.camera_button = QPushButton('Камера')
        self.camera_button.clicked.connect(self.camera)
        bar.addWidget(self.camera_button)
        if review_only:
            for control in (self.new_series_label,self.role,self.record_button,self.camera_button):control.hide()
            bar.addWidget(QLabel('Проверка подготовленных кадров · камера выключена'))
        bar.addStretch()
        folder = QPushButton('Папка данных');folder.clicked.connect(lambda:os.startfile(self.root))
        bar.addWidget(folder)
        layout.addLayout(bar)
        self.instruction = QLabel('Запишите три отдельные серии: обучение, проверка и тест. Меняйте ракурсы и немного положение руки.')
        self.instruction.setWordWrap(True)
        layout.addWidget(self.instruction)
        self.canvas = AnnotationCanvas();layout.addWidget(self.canvas,1)
        self.progress = QProgressBar();self.progress.setRange(0,100);self.progress.setVisible(False)
        layout.addWidget(self.progress)
        self.sessions = QComboBox();self.sessions.currentIndexChanged.connect(self.load_session)
        layout.addWidget(self.sessions)
        self.slider = QSlider(Qt.Horizontal);self.slider.valueChanged.connect(self.show_frame)
        layout.addWidget(self.slider)
        edit = QHBoxLayout()
        self.joints = QComboBox()
        for i,name in enumerate(JOINTS): self.joints.addItem(f'{i} · {name}')
        self.joints.currentIndexChanged.connect(self.select_joint)
        self.canvas.selected.connect(self.joints.setCurrentIndex)
        self.canvas.changed.connect(self.edited)
        edit.addWidget(self.joints)
        self.hidden = QCheckBox('Точка не видна');self.hidden.toggled.connect(self.hide_joint)
        edit.addWidget(self.hidden)
        self.contact = QComboBox()
        for title,value in [('Касание не отмечено',None),('Разомкнуты','open'),('Соприкасаются','closed'),('Неясно','uncertain')]: self.contact.addItem(title,value)
        self.contact.currentIndexChanged.connect(self.edited)
        edit.addWidget(self.contact)
        self.no_hand = QCheckBox('Руки нет');self.no_hand.toggled.connect(self.edited)
        edit.addWidget(self.no_hand)
        layout.addLayout(edit)
        buttons = QHBoxLayout()
        back = QPushButton('← Назад');back.clicked.connect(lambda:self.slider.setValue(self.index-1));buttons.addWidget(back)
        skip = QPushButton('Дальше →');skip.clicked.connect(lambda:self.slider.setValue(self.index+1));buttons.addWidget(skip)
        self.confirm = QPushButton('Подтвердить и дальше · Enter');self.confirm.clicked.connect(self.review);buttons.addWidget(self.confirm)
        export = QPushButton('Экспорт проверенных');export.clicked.connect(self.export);buttons.addWidget(export)
        layout.addLayout(buttons)
        self.help = QLabel('Тяните точки мышью; ПКМ — скрыть или показать. Подтверждайте только проверенные видимые суставы. Всё сохраняется локально.')
        self.help.setWordWrap(True);layout.addWidget(self.help)
        self.status = QLabel('Системная мышь в этом окне не используется.');self.status.setWordWrap(True);layout.addWidget(self.status)
        self.shortcuts = []
        for key,callback in [('Return',self.review),('Right',lambda:self.slider.setValue(self.index+1)),('Left',lambda:self.slider.setValue(self.index-1))]:
            shortcut=QShortcut(QKeySequence(key),self);shortcut.activated.connect(callback);self.shortcuts.append(shortcut)
        self.refresh_sessions()
        self.timer=QTimer(self);self.timer.timeout.connect(self.tick);self.timer.start(33)

    def edited(self,*args):
        self.dirty=True

    def select_joint(self,index):
        self.canvas.joint=index
        self.hidden.blockSignals(True);self.hidden.setChecked(not bool(self.canvas.points[index][2]));self.hidden.blockSignals(False)
        self.canvas.update()

    def hide_joint(self,hidden):
        self.canvas.points[self.canvas.joint][2]=0 if hidden else 2
        self.edited();self.canvas.update()

    def save_draft(self):
        if self.dirty and self.session and not self.recording and not self.finishing and self.session.data['frames']:
            row=self.session.data['frames'][self.index]
            row.update(keypoints=[list(p) for p in self.canvas.points],contact=self.contact.currentData(),no_hand=self.no_hand.isChecked(),reviewed=False)
            self.session.save()
        self.dirty=False

    def refresh_sessions(self,selected=None):
        self.sessions.blockSignals(True);self.sessions.clear()
        for path in sorted((self.root/'sessions').glob('*/session.json')):
            session=DatasetSession.load(path.parent)
            n=len(session.data['frames']);reviewed=sum(bool(r['reviewed']) for r in session.data['frames'])
            title=session.data.get('display_name',path.parent.name)
            self.sessions.addItem(f'{title} · {session.data["role"]} · проверено {reviewed}/{n}',str(path.parent))
        index=self.sessions.findData(str(selected)) if selected else self.sessions.count()-1
        self.sessions.setCurrentIndex(index);self.sessions.blockSignals(False)
        if index>=0: self.load_session(index)
        else: self.canvas.editable=False

    def load_session(self,index):
        if self.recording or self.finishing or index<0:return
        self.save_draft()
        self.session=DatasetSession.load(self.sessions.itemData(index));self.index=0
        self.slider.blockSignals(True);self.slider.setRange(0,max(0,len(self.session.data['frames'])-1));self.slider.setValue(0);self.slider.blockSignals(False)
        self.show_frame(0)

    def show_frame(self,index):
        if self.recording or self.finishing or not self.session or not self.session.data['frames']:return
        self.save_draft();self.index=index
        row=self.session.data['frames'][index]
        image=cv2.imdecode(np.frombuffer((self.session.folder/row['image']).read_bytes(),np.uint8),cv2.IMREAD_COLOR)
        self.canvas.set_image(image,row['keypoints']);self.canvas.editable=True
        self.contact.blockSignals(True);self.contact.setCurrentIndex(max(0,self.contact.findData(row['contact'])));self.contact.blockSignals(False)
        self.no_hand.blockSignals(True);self.no_hand.setChecked(row['no_hand']);self.no_hand.blockSignals(False)
        self.select_joint(self.joints.currentIndex());self.dirty=False
        self.instruction.setText(f'Кадр {index+1} / {len(self.session.data["frames"])} · '+('проверен' if row['reviewed'] else 'черновик'))
        self.status.setText('Подсказка: '+row['provider']+'. Текст задания записи не считается правильной меткой касания.')
        if 'video_seconds' in row:
            context=row.get('source_label','')+f' · {row["video_seconds"]:.2f} с'
            reasons=row.get('review_reasons',[])
            names={'pose_missing':'модель не нашла позу','few_proposals':'мало предсказаний',
                'models_disagree':'модели расходятся','uncertain_or_outside_joints':'есть сомнительные/скрытые точки',
                'neighbor_box_only':'область взята с соседнего кадра','user_marker':'рядом ваша метка',
                'temporal_outlier':'одиночный скачок суставов',
                'assistant_visibility_check':'видимость уточнена при предварительном просмотре',
                'assistant_proposal_choice':'предварительно выбран другой вариант скелета',
                'assistant_no_hand':'при предварительном просмотре рука не видна'}
            note=', '.join(names.get(r,r) for r in reasons) or 'проверьте видимость суставов и касание'
            self.status.setText(context+' · '+row['provider']+' · '+note+'. Это черновик, не эталон.')

    def record(self):
        if self.review_only:return
        if self.finishing:return
        if self.recording:
            self.recording=False;self.finishing=True;self.record_button.setEnabled(False);return
        state=self.service.latest()
        if not state.ready or state.frame is None:
            self.status.setText(state.error or 'Дождитесь камеры или выберите её в настройках.');return
        self.save_draft()
        self.session=DatasetSession(self.root,self.role.currentData())
        self.started=monotonic();self.last_capture=-float('inf');self.last_sequence=-1
        self.recording=True;self.canvas.editable=False
        self.sessions.setEnabled(False);self.slider.setEnabled(False);self.role.setEnabled(False);self.camera_button.setEnabled(False)
        self.record_button.setText('Закончить запись');self.progress.setVisible(True)

    def tick(self):
        state=self.service.latest()
        self.record_button.setEnabled(not self.finishing and (self.recording or state.ready))
        if self.recording:
            elapsed=monotonic()-self.started;phase=min(len(PHASES)-1,int(elapsed/self.PHASE_SECONDS))
            self.instruction.setText(PHASES[phase]);self.progress.setValue(min(100,round(elapsed/(len(PHASES)*self.PHASE_SECONDS)*100)))
            if state.frame is not None:
                self.canvas.set_image(state.frame)
                if state.frame_timestamp is not None and state.frame_sequence!=self.last_sequence and elapsed-self.last_capture>=self.SAMPLE_INTERVAL:
                    self.recorder.submit(self.session,state.frame,state.frame_timestamp,state.frame_sequence,PHASES[phase])
                    self.last_sequence=state.frame_sequence;self.last_capture=elapsed
            self.status.setText(f'Сохранено {len(self.session.data["frames"])} · пропущено {self.session.data["dropped_samples"]}. Касания ещё не размечены.')
            if elapsed>=len(PHASES)*self.PHASE_SECONDS:self.record()
        elif self.finishing:
            self.status.setText('Сохраняем оставшиеся кадры…')
            if self.recorder.pending==0:
                self.session.save();self.finishing=False
                self.record_button.setText('Записать 30 секунд');self.record_button.setEnabled(True);self.progress.setVisible(False)
                for control in (self.sessions,self.slider,self.role,self.camera_button):control.setEnabled(True)
                self.refresh_sessions(self.session.folder)
                if self.recorder.error:self.status.setText(self.recorder.error)
        elif self.session is None and state.frame is not None:
            self.canvas.set_image(state.frame)
            self.status.setText(state.error or 'Готово к записи. Кадры сохраняются только после нажатия кнопки.')

    def review(self):
        if self.recording or self.finishing or not self.session or not self.session.data['frames']:return
        try:
            self.session.review(self.index,self.canvas.points,self.contact.currentData(),no_hand=self.no_hand.isChecked())
            self.dirty=False
            reviewed=sum(bool(r['reviewed']) for r in self.session.data['frames'])
            title=self.session.data.get('display_name',self.session.folder.name)
            self.sessions.setItemText(self.sessions.currentIndex(),
                f'{title} · {self.session.data["role"]} · проверено {reviewed}/{len(self.session.data["frames"])}')
            if self.index+1<len(self.session.data['frames']):self.slider.setValue(self.index+1)
            else:self.show_frame(self.index)
        except (ValueError,OSError) as error:self.status.setText(str(error))

    def export(self):
        if self.recording or self.finishing:return
        self.save_draft()
        try:self.status.setText('Экспорт готов: '+str(export_verified(self.root))+'. Папка export в наборе данных.')
        except (ValueError,OSError) as error:self.status.setText(str(error))

    def camera(self):
        if self.review_only:return
        from ..ui.camera_page import CameraPage
        self.service.begin_configuration()
        dialog=QDialog(self);dialog.setWindowTitle('Камера');dialog.resize(680,650)
        layout=QVBoxLayout(dialog);page=CameraPage(self.service);layout.addWidget(page)
        done=QPushButton('Готово');done.clicked.connect(dialog.accept);layout.addWidget(done)
        timer=QTimer(dialog);timer.timeout.connect(lambda:page.present(self.service.latest()));timer.start(100)
        try:dialog.exec()
        finally:
            timer.stop();page.close_editor();page.cancel_draft();self.service.end_configuration()

    def closeEvent(self,event):
        self.timer.stop();self.save_draft();self.recorder.finish()
        if self.session:self.session.save()
        self.service.close();event.accept()


def run():
    app=QApplication.instance() or QApplication(sys.argv)
    app.setFont(QFont('Segoe UI',10))
    geometry=app.primaryScreen().geometry();screen=ScreenRect(geometry.x(),geometry.y(),geometry.width(),geometry.height())
    store=SettingsStore(DEFAULT_ROOT/'capture-settings.json')
    if not store.path.exists():
        store.save(replace(SettingsStore().load(),source='camera'))
    service=ApplicationService(screen,VirtualMouse(screen),store=store,model_factory=CaptureOnlyModel,visible_contact=True)
    window=TrainingWindow(service);window.show();service.start()
    try:return app.exec()
    finally:service.close();service.wait_closed()
