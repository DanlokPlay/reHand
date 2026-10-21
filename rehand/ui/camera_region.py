"""Edit the image used by recognition, using the uncropped camera preview."""
from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QDialog, QHBoxLayout, QSizePolicy, QVBoxLayout, QWidget

from ..camera.framing import FULL_FRAME, validated_region
from .common import button, label


class RegionEditor(QWidget):
    def __init__(self, region=FULL_FRAME, mirror=False):
        super().__init__()
        self.region, self.mirror = validated_region(region), mirror
        self.image = QImage()
        self._drag = None
        self.setMinimumSize(320, 220)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setAccessibleName('Область кадра: выделите прямоугольник или перетащите его углы')

    def present(self, frame):
        if frame is not None:
            h, w = frame.shape[:2]
            image = QImage(frame.data, w, h, frame.strides[0], QImage.Format_BGR888).copy()
            self.image = image.flipped(Qt.Horizontal) if self.mirror else image
            self.update()

    def image_rect(self):
        if self.image.isNull():
            return QRectF(self.rect())
        size = self.image.size().scaled(self.size(), Qt.KeepAspectRatio)
        return QRectF((self.width()-size.width())/2, (self.height()-size.height())/2, size.width(), size.height())

    def display_region(self):
        l, t, r, b = self.region
        return (1-r, t, 1-l, b) if self.mirror else self.region

    def selection_rect(self):
        rect = self.image_rect()
        l, t, r, b = self.display_region()
        return QRectF(rect.x()+l*rect.width(), rect.y()+t*rect.height(),
                      (r-l)*rect.width(), (b-t)*rect.height())

    def normalized_point(self, point):
        rect = self.image_rect()
        return (max(0, min(1, (point.x()-rect.x())/max(1, rect.width()))),
                max(0, min(1, (point.y()-rect.y())/max(1, rect.height()))))

    def mousePressEvent(self, event):
        if event.button() != Qt.LeftButton or self.image.isNull() or not self.image_rect().contains(event.position()):
            return
        point, rect = self.normalized_point(event.position()), self.selection_rect()
        corners = (rect.topLeft(), rect.topRight(), rect.bottomRight(), rect.bottomLeft())
        corner = next((i for i, p in enumerate(corners)
                       if (p-event.position()).manhattanLength() <= 20), None)
        if corner is not None:
            self._drag = ('resize', self.normalized_point(corners[(corner+2) % 4]), self.display_region())
        elif rect.contains(event.position()):
            self._drag = ('move', point, self.display_region())
        else:
            self._drag = ('resize', point, self.display_region())

    def mouseMoveEvent(self, event):
        if self._drag is None:
            return
        mode, origin, previous = self._drag
        x, y = self.normalized_point(event.position())
        if mode == 'move':
            l, t, r, b = previous
            dx = max(-l, min(1-r, x-origin[0]))
            dy = max(-t, min(1-b, y-origin[1]))
            region = l+dx, t+dy, r+dx, b+dy
        else:
            l, t = min(.9, min(x, origin[0])), min(.9, min(y, origin[1]))
            r, b = max(l+.1, max(x, origin[0])), max(t+.1, max(y, origin[1]))
            region = l, t, min(1, r), min(1, b)
        l, t, r, b = region
        self.region = validated_region((1-r, t, 1-l, b) if self.mirror else region)
        self.update()

    def mouseReleaseEvent(self, event):
        if self._drag is not None:
            self.mouseMoveEvent(event)
        self._drag = None

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor('#12181f'))
        if self.image.isNull():
            painter.setPen(QColor('#99a8bd'))
            painter.drawText(self.rect(), Qt.AlignCenter, 'Подключите камеру телефона')
            return
        rect, selected = self.image_rect(), self.selection_rect()
        painter.drawImage(rect, self.image)
        shade = QColor(0, 0, 0, 145)
        for area in (QRectF(rect.left(), rect.top(), rect.width(), selected.top()-rect.top()),
                     QRectF(rect.left(), selected.bottom(), rect.width(), rect.bottom()-selected.bottom()),
                     QRectF(rect.left(), selected.top(), selected.left()-rect.left(), selected.height()),
                     QRectF(selected.right(), selected.top(), rect.right()-selected.right(), selected.height())):
            painter.fillRect(area, shade)
        painter.setPen(QPen(QColor('#adc7ff'), 2))
        painter.drawRect(selected)
        painter.setBrush(QColor('#adc7ff'))
        for p in (selected.topLeft(), selected.topRight(), selected.bottomLeft(), selected.bottomRight()):
            painter.drawRect(QRectF(p.x()-4, p.y()-4, 8, 8))


class CameraRegionDialog(QDialog):
    def __init__(self, service, parent=None):
        super().__init__(parent)
        self.service = service
        self.key = 'phone_front_region' if service.settings.facing == 'front' else 'phone_back_region'
        self._editing = True
        service.begin_configuration()
        self.setWindowTitle('Область кадра · reHand')
        self.resize(800, 620)
        self.setMinimumSize(500, 430)
        layout = QVBoxLayout(self)
        layout.addWidget(label('Область кадра', 'status'))
        hint = label('Перемещайте рамку и тяните за углы.', 'muted')
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.editor = RegionEditor(getattr(service.settings, self.key), service.settings.inverse_x)
        layout.addWidget(self.editor, 1)
        self.size_label = label('', 'muted')
        layout.addWidget(self.size_label)
        actions = QHBoxLayout()
        actions.addWidget(button('Весь кадр', self.reset, 'quiet'))
        actions.addStretch()
        actions.addWidget(button('Отмена', self.reject, 'quiet'))
        self.apply_button = button('Применить', self.apply, 'primary')
        actions.addWidget(self.apply_button)
        layout.addLayout(actions)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh_state)
        self.timer.start(50)
        self._sequence = None
        self.refresh_state()

    def reset(self):
        self.editor.region = FULL_FRAME
        self.editor.update()

    def refresh_state(self):
        snapshot = self.service.latest()
        key = snapshot.generation, snapshot.frame_sequence
        if key != self._sequence:
            self._sequence = key
            self.editor.present(snapshot.full_frame if snapshot.full_frame is not None else snapshot.frame)
        l, t, r, b = self.editor.region
        self.size_label.setText(f'Область: {(r-l)*100:.0f}% ширины · {(b-t)*100:.0f}% высоты. После настройки управление останется на паузе.')
        self.apply_button.setEnabled(not self.editor.image.isNull())

    def apply(self):
        if not self.apply_button.isEnabled():
            return
        self.service.set_settings(**{self.key: self.editor.region})
        self.accept()

    def done(self, result):
        self.timer.stop()
        if self._editing:
            self._editing = False
            self.service.end_configuration()
        super().done(result)
