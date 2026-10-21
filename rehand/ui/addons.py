from PySide6.QtCore import Qt,QTimer
from PySide6.QtWidgets import QDialog,QHBoxLayout,QVBoxLayout

from .common import CheckBox,button,card,label


class AddonsDialog(QDialog):
    def __init__(self,service,parent=None):
        super().__init__(parent)
        self.service = service
        self.setWindowTitle('Надстройки · reHand')
        self.setWindowModality(Qt.WindowModal)
        self.resize(600,500)
        root = QVBoxLayout(self)
        root.addWidget(label('Надстройки для проверки','pageTitle'))
        intro = label('Включайте по одной, затем сравните вместе. Изменение оставляет управление на паузе.','muted')
        intro.setWordWrap(True)
        root.addWidget(intro)
        first,layout = card()
        self.refiner = CheckBox('Уточнение пальцев · RTMPose')
        layout.addWidget(self.refiner)
        text = label('Другая модель определяет касание по изображению кисти. Курсор продолжает следовать ладони MediaPipe. Для отпускания покажите зазор между пальцами.','muted')
        text.setWordWrap(True)
        layout.addWidget(text)
        root.addWidget(first)
        second,layout = card()
        self.flow = CheckBox('Сопровождение пальцев между кадрами')
        layout.addWidget(self.flow)
        text = label('Кратко сопровождает точки при резких скачках распознавания. Сопровождаемые точки показываются пунктиром и не начинают новое нажатие.','muted')
        text.setWordWrap(True)
        layout.addWidget(text)
        root.addWidget(second)
        self.status = label('','muted')
        self.status.setWordWrap(True)
        self.status.setMaximumHeight(100)
        root.addWidget(self.status)
        footer = QHBoxLayout()
        footer.addWidget(button('Выключить обе',lambda:service.set_settings(hand_refiner=False,finger_flow=False),'quiet'))
        footer.addStretch()
        footer.addWidget(button('Закрыть',self.accept,'primary'))
        root.addLayout(footer)
        self.refiner.toggled.connect(lambda value:service.set_settings(hand_refiner=value))
        self.flow.toggled.connect(lambda value:service.set_settings(finger_flow=value))
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.present)
        self.timer.start(200)
        self.finished.connect(lambda _:service.end_configuration())
        self.present()

    def present(self):
        state = self.service.latest()
        for checkbox,value in ((self.refiner,self.service.settings.hand_refiner),
                               (self.flow,self.service.settings.finger_flow)):
            checkbox.blockSignals(True)
            checkbox.setChecked(value)
            checkbox.blockSignals(False)
        age = f' · Возраст точек: {state.finger_age_ms:.0f} мс' if state.finger_age_ms is not None else ''
        detail = '\n'+state.finger_status if state.hand_refiner and state.finger_status else ''
        self.status.setText(state.addon_status+'\nИсточник касания: '+state.finger_source+age+detail)
        self.status.setToolTip(state.addon_status)
