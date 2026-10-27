"""Consistent controls shared by the main screen and overlays."""
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QCheckBox, QFrame, QHBoxLayout, QLabel, QPushButton, QSlider, QStyle, QStyleOptionButton, QVBoxLayout, QWidget


def label(text='', name=''):
    item = QLabel(text)
    item.setObjectName(name)
    return item


class CheckBox(QCheckBox):
    def paintEvent(self, event):
        super().paintEvent(event)
        if self.isChecked():
            option = QStyleOptionButton()
            self.initStyleOption(option)
            rect = self.style().subElementRect(QStyle.SE_CheckBoxIndicator, option, self)
            painter = QPainter(self)
            painter.setRenderHint(QPainter.Antialiasing)
            painter.setPen(QPen(QColor('#13223b'), 2.2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            a = QPointF(rect.left()+rect.width()*.24, rect.top()+rect.height()*.50)
            b = QPointF(rect.left()+rect.width()*.43, rect.top()+rect.height()*.69)
            c = QPointF(rect.left()+rect.width()*.76, rect.top()+rect.height()*.30)
            painter.drawLine(a, b)
            painter.drawLine(b, c)


class ActionButton(QPushButton):
    def __init__(self, text, callback, name=''):
        super().__init__(text)
        self.setObjectName(name)
        self.setCursor(Qt.PointingHandCursor)
        self.setMinimumHeight(34)
        self.setFocusPolicy(Qt.StrongFocus)
        self.clicked.connect(callback)

    def changeEvent(self, event):
        if event.type() == QEvent.EnabledChange:
            self.setCursor(Qt.PointingHandCursor if self.isEnabled() else Qt.ArrowCursor)
        super().changeEvent(event)


def button(text, callback, name=''):
    return ActionButton(text, callback, name)


def card(title='', *, compact=False):
    frame = QFrame()
    frame.setObjectName('card')
    layout = QVBoxLayout(frame)
    margin = 14 if compact else 18
    layout.setContentsMargins(margin, margin, margin, margin)
    layout.setSpacing(8 if compact else 12)
    if title:
        layout.addWidget(label(title, 'sectionTitle'))
    return frame, layout


class SliderField(QWidget):
    def __init__(self, title, minimum, maximum, value, callback, tooltip=''):
        super().__init__()
        self.setObjectName('sliderField')
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(9)
        row = QHBoxLayout()
        title_label = label(title)
        title_label.setWordWrap(True)
        row.addWidget(title_label, 1)
        self.value_label = label(str(value), 'value')
        self.value_label.setMinimumWidth(34)
        self.value_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        row.addWidget(self.value_label)
        layout.addLayout(row)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(minimum, maximum)
        self.slider.setValue(value)
        self.slider.setAccessibleName(title)
        self.slider.setToolTip(tooltip)
        self.slider.setCursor(Qt.PointingHandCursor)
        self.slider.valueChanged.connect(lambda v: self.value_label.setText(str(v)))
        self.slider.valueChanged.connect(callback)
        layout.addWidget(self.slider)

    def present(self, value):
        if self.slider.value() != value:
            self.slider.blockSignals(True)
            self.slider.setValue(value)
            self.slider.blockSignals(False)
            self.value_label.setText(str(value))
