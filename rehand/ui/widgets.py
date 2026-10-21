from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from ..config import COMPACT_CONTROL_AREA
from ..presentation import normalized_cursor


CONNECTIONS = ((0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(5,9),(9,10),(10,11),(11,12),
               (9,13),(13,14),(14,15),(15,16),(13,17),(0,17),(17,18),(18,19),(19,20))


class VideoWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(320, 180)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.image = QImage()
        self._display_image = QImage()
        self.sequence = self.generation = -1
        self.landmarks = ()
        self.predicted = False
        self.mirror = True
        self.skeleton = True
        self.control_area = COMPACT_CONTROL_AREA
        self.message = 'Подключение камеры'

    def present(self, snapshot, settings):
        changed = (snapshot.generation, snapshot.frame_sequence) != (self.generation, self.sequence)
        mirror_changed = self.mirror != settings.inverse_x
        area = settings.active_control_area
        message = snapshot.error or snapshot.stage
        landmarks = snapshot.finger_landmarks or snapshot.landmarks
        repaint = (changed or self.landmarks != landmarks or self.predicted != snapshot.finger_predicted or mirror_changed
                   or self.skeleton != settings.skeleton or self.control_area != area
                   or self.message != message)
        if snapshot.frame is None:
            repaint = repaint or not self.image.isNull()
            self.image = QImage()
        elif changed:
            frame = snapshot.frame
            height, width = frame.shape[:2]
            self.image = QImage(frame.data, width, height, frame.strides[0], QImage.Format_BGR888).copy()
        if changed or mirror_changed or self.image.isNull():
            self._display_image = self.image.flipped(Qt.Horizontal) if settings.inverse_x else self.image
        self.generation, self.sequence = snapshot.generation, snapshot.frame_sequence
        self.landmarks = landmarks
        self.predicted = snapshot.finger_predicted and bool(snapshot.finger_landmarks)
        self.mirror, self.skeleton = settings.inverse_x, settings.skeleton
        self.control_area = area
        self.message = message
        if repaint:
            self.update()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor('#12181f'))
        if self.image.isNull():
            painter.setPen(QColor('#98a7ba'))
            painter.drawText(self.rect().adjusted(25,25,-25,-25), Qt.AlignCenter | Qt.TextWordWrap, self.message)
            return
        scaled = self.image.size().scaled(self.size(), Qt.KeepAspectRatio)
        rect = QRectF((self.width()-scaled.width())/2, (self.height()-scaled.height())/2, scaled.width(), scaled.height())
        painter.drawImage(rect, self._display_image)
        def point(x,y):
            return QPointF(rect.left() + (1-x if self.mirror else x)*rect.width(), rect.top()+y*rect.height())
        area = self.control_area
        first = point(area.left,area.top)
        second = point(area.right,area.bottom)
        painter.setPen(QPen(QColor('#9bbbeb'),1,Qt.DashLine))
        painter.drawRect(QRectF(first,second).normalized())
        if self.skeleton and len(self.landmarks)==21:
            painter.save()
            painter.setClipRect(rect)
            points = [point(x,y) for x,y in self.landmarks]
            if self.predicted: painter.setOpacity(.65)
            painter.setPen(QPen(QColor('#93b7f1'),2,Qt.DashLine if self.predicted else Qt.SolidLine))
            for a,b in CONNECTIONS:
                painter.drawLine(points[a],points[b])
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor('#c4d9fc'))
            for p in points:
                painter.drawEllipse(p,3,3)
            painter.setBrush(QColor('#8ee4c0'))
            painter.drawEllipse(points[4],5,5)
            painter.setBrush(QColor('#ffc87e'))
            painter.drawEllipse(points[8],5,5)
            painter.restore()


class CursorScreen(QWidget):
    targetChanged = Signal(object)

    def __init__(self, screen, *, interactive=False, parent=None):
        super().__init__(parent)
        self.screen = screen
        self.interactive = interactive
        self.cursor = self.target = None
        self.pressed = False
        self.clicked = False
        self.setMinimumSize(160,95)
        self.setSizePolicy(QSizePolicy.Expanding,QSizePolicy.Expanding)

    def screen_rect(self):
        area = QRectF(self.rect().adjusted(8,8,-8,-8))
        aspect = self.screen.width / max(1,self.screen.height)
        width = min(area.width(),area.height()*aspect)
        height = width/aspect
        return QRectF(area.center().x()-width/2,area.center().y()-height/2,width,height)

    def present(self, position, pressed=False, clicked=False):
        cursor = normalized_cursor(position,self.screen)
        if (cursor, pressed, clicked) == (self.cursor, self.pressed, self.clicked):
            return
        self.cursor = cursor
        self.pressed,self.clicked = pressed,clicked
        self.update()

    def mousePressEvent(self,event):
        rect = self.screen_rect()
        if self.interactive and event.button()==Qt.LeftButton and rect.contains(event.position()):
            self.target = ((event.position().x()-rect.left())/rect.width(),
                           (event.position().y()-rect.top())/rect.height())
            self.targetChanged.emit(self.target)
            self.update()

    def paintEvent(self,_event):
        painter=QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        rect=self.screen_rect()
        painter.setPen(QPen(QColor('#3a475a'),1))
        painter.setBrush(QColor('#111820'))
        painter.drawRoundedRect(rect,6,6)
        painter.setPen(QPen(QColor('#202e3d'),1))
        for fraction in (.25,.5,.75):
            painter.drawLine(QPointF(rect.left()+rect.width()*fraction,rect.top()),QPointF(rect.left()+rect.width()*fraction,rect.bottom()))
            painter.drawLine(QPointF(rect.left(),rect.top()+rect.height()*fraction),QPointF(rect.right(),rect.top()+rect.height()*fraction))
        def point(value):
            return QPointF(rect.left()+value[0]*rect.width(),rect.top()+value[1]*rect.height())
        if self.target:
            p=point(self.target)
            painter.setPen(QPen(QColor('#f2c477'),2))
            painter.drawLine(p+QPointF(-8,0),p+QPointF(8,0))
            painter.drawLine(p+QPointF(0,-8),p+QPointF(0,8))
        if self.cursor:
            p=point(self.cursor)
            if self.pressed or self.clicked:
                painter.setPen(QPen(QColor('#71dbb2'),2))
                painter.setBrush(QColor('#71dbb230'))
                painter.drawEllipse(p,12,12)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor('#b2cbff'))
            painter.drawEllipse(p,5,5)
        painter.setPen(QColor('#8392a8'))
        painter.setFont(QFont('Segoe UI',8))
        painter.drawText(rect.adjusted(10,0,-10,-6),Qt.AlignLeft|Qt.AlignBottom,f'{self.screen.width} × {self.screen.height}')
