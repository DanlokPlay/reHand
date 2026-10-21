from __future__ import annotations

from dataclasses import replace

from PySide6.QtCore import QPointF, Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QDialog, QDoubleSpinBox, QGridLayout, QHBoxLayout, QStyle, QStyleOptionSpinBox, QVBoxLayout

from ..config import COMPACT_CONTROL_AREA, area_from_margins, area_margins, control_area_for
from .common import button, label
from .widgets import VideoWidget


def area_values(area):
    return area.left, area.right, area.top, area.bottom


class MarginField(QDoubleSpinBox):
    def paintEvent(self, event):
        super().paintEvent(event)
        option = QStyleOptionSpinBox()
        self.initStyleOption(option)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(QPen(QColor('#adc7ff'),1.3))
        for control, direction in ((QStyle.SC_SpinBoxUp,-1),(QStyle.SC_SpinBoxDown,1)):
            center = self.style().subControlRect(QStyle.CC_SpinBox,option,control,self).center()
            x,y = center.x(),center.y()
            painter.drawLine(QPointF(x-3,y-direction),QPointF(x,y+direction))
            painter.drawLine(QPointF(x,y+direction),QPointF(x+3,y-direction))


class ControlAreaDialog(QDialog):
    """Edit a local draft; only Apply publishes bounds to the controller."""

    def __init__(self, service, parent=None):
        super().__init__(parent)
        self.service = service
        service.begin_configuration()
        self._editing = True
        self.setWindowTitle('Зона управления · reHand')
        self.resize(760, 600)
        self.setMinimumSize(520, 460)
        self._mirror = service.settings.inverse_x
        self._draft_area = control_area_for('custom', service.settings.custom_area)
        layout = QVBoxLayout(self)
        layout.addWidget(label('Зона управления', 'status'))
        self.video = VideoWidget()
        layout.addWidget(self.video, 1)
        layout.addWidget(label('Отступы от краёв видео, %', 'muted'))
        grid = QGridLayout()
        self.fields = {}
        for index, (name, title) in enumerate((('left','Слева'), ('right','Справа'),
                                               ('top','Сверху'), ('bottom','Снизу'))):
            row, column = divmod(index, 2)
            grid.addWidget(label(title), row, column*2)
            field = MarginField()
            field.setRange(0, 90)
            field.setDecimals(1)
            field.setSingleStep(1)
            field.setSuffix(' %')
            field.setAccessibleName(title)
            self.fields[name] = field
            grid.addWidget(field, row, column*2+1)
            field.valueChanged.connect(self.update_draft)
        layout.addLayout(grid)
        self.feedback = label('', 'error')
        self.feedback.setWordWrap(True)
        layout.addWidget(self.feedback)
        actions = QHBoxLayout()
        self.reset_button = button('Как в стандарте', self.reset_draft, 'quiet')
        actions.addWidget(self.reset_button)
        actions.addStretch()
        self.cancel_button = button('Отмена', self.reject, 'quiet')
        actions.addWidget(self.cancel_button)
        self.apply_button = button('Применить', self.apply, 'primary')
        self.apply_button.setDefault(True)
        self.cancel_button.setAutoDefault(False)
        self.reset_button.setAutoDefault(False)
        actions.addWidget(self.apply_button)
        layout.addLayout(actions)
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.timeout.connect(self.refresh_state)
        self.timer.start(33)
        self.fill_fields()
        self.refresh_state()

    def fill_fields(self):
        for field, value in zip(self.fields.values(), area_margins(self._draft_area, self._mirror)):
            field.blockSignals(True)
            field.setValue(value)
            field.blockSignals(False)
        self.feedback.setText('')
        self.apply_button.setEnabled(True)

    def update_draft(self, *_):
        left, right, top, bottom = (field.value() for field in self.fields.values())
        area = area_from_margins(left,right,top,bottom,mirror=self._mirror)
        if area is None:
            self.feedback.setText('Сумма отступов слева и справа — не больше 90%.' if left+right > 90
                                  else 'Сумма отступов сверху и снизу — не больше 90%.')
        else:
            self._draft_area = area
            self.feedback.setText('')
        self.apply_button.setEnabled(area is not None)
        self.refresh_state()

    def reset_draft(self):
        self._draft_area = COMPACT_CONTROL_AREA
        self.fill_fields()
        self.refresh_state()

    def refresh_state(self):
        settings = self.service.settings
        if self._mirror != settings.inverse_x:
            self._mirror = settings.inverse_x
            self.fill_fields()
        draft = replace(settings,control_area='custom',custom_area=area_values(self._draft_area))
        self.video.present(self.service.latest(),draft)

    def apply(self):
        # Finish text still being edited before checking cross-field limits.
        for field in self.fields.values(): field.interpretText()
        self.update_draft()
        if not self.apply_button.isEnabled():
            return
        self.service.set_settings(control_area='custom',custom_area=area_values(self._draft_area))
        self.accept()

    def done(self, result):
        self.timer.stop()
        if self._editing:
            self._editing = False
            self.service.end_configuration()
        super().done(result)
