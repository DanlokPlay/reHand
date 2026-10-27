from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QVBoxLayout, QWidget

from .common import CheckBox, SliderField, button, card, label
from .control_area import ControlAreaDialog


class SettingsPage(QWidget):
    def __init__(self, service):
        super().__init__()
        self.service = service
        self._area_dialog = None
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        clicks, content = card('Управление', compact=True)
        self.scroll_field = SliderField('Скорость прокрутки', 1, 20, service.settings.scroll_speed,
                                       lambda value: service.set_settings(scroll_speed=value))
        self.slowdown_field = SliderField('Замедление перед кликом', 0, 100, service.settings.pinch_slowdown,
                                        lambda value: service.set_settings(pinch_slowdown=value),
                                        'Замедляет курсор при сближении пальцев. 0 — выключено.')
        self.release_field = SliderField('Раскрытие для отпускания', 0, 100, service.settings.drag_release,
                                       lambda value: service.set_settings(drag_release=value),
                                       'Меньшее значение позволяет раньше отпустить захват.')
        content.addWidget(self.scroll_field)
        content.addWidget(self.slowdown_field)
        content.addWidget(self.release_field)
        content.addWidget(button('Сбросить управление', lambda: service.set_settings(scroll_speed=5, pinch_slowdown=0, drag_release=30), 'quiet'))
        reset_profile = button('Сбросить настройку щипка', service.reset_pinch_profile, 'quiet')
        reset_profile.setVisible(service.experimental_pinch)
        content.addWidget(reset_profile)
        root.addWidget(clicks)
        self.advanced_panel = QWidget(self)
        advanced = QVBoxLayout(self.advanced_panel)
        advanced.setContentsMargins(0, 0, 0, 0)
        display, content = card('Отображение', compact=True)
        self.mirror = CheckBox('Зеркальное движение')
        self.mirror.setToolTip('Курсор движется в ту же сторону, что и рука в зеркальном предпросмотре.')
        self.mirror.toggled.connect(lambda value: service.set_settings(inverse_x=value))
        self.skeleton = CheckBox('Показывать точки руки')
        self.skeleton.toggled.connect(lambda value: service.set_settings(skeleton=value))
        for control in (self.mirror, self.skeleton):
            control.setCursor(Qt.PointingHandCursor)
            content.addWidget(control)
        area, content = card('Зона управления', compact=True)
        row = QHBoxLayout()
        self.area_selector = QComboBox()
        self.area_selector.addItem('Стандартная', 'compact')
        self.area_selector.addItem('Своя зона', 'custom')
        self.area_selector.setToolTip('Часть изображения, в которой движение ладони перемещает курсор.')
        self.area_selector.currentIndexChanged.connect(lambda _: self.service.set_settings(control_area=self.area_selector.currentData()))
        row.addWidget(self.area_selector, 1)
        self.area_edit_button = button('Изменить', self.show_area, 'quiet')
        row.addWidget(self.area_edit_button)
        content.addLayout(row)
        advanced.addWidget(display)
        advanced.addWidget(area)
        advanced.addStretch()
        self.advanced_panel.show()
        self.present(service.latest())

    def show_area(self):
        if self._area_dialog is not None:
            self._area_dialog.raise_()
            return
        dialog = ControlAreaDialog(self.service, self)
        self._area_dialog = dialog
        def finished():
            self._area_dialog = None
            dialog.deleteLater()
        dialog.finished.connect(finished)
        dialog.open()

    def close_editor(self):
        if self._area_dialog is not None:
            self._area_dialog.close()

    def present(self, state):
        settings = self.service.settings
        for control, value in ((self.mirror, settings.inverse_x), (self.skeleton, settings.skeleton)):
            control.blockSignals(True)
            control.setChecked(value)
            control.blockSignals(False)
        self.slowdown_field.present(settings.pinch_slowdown)
        self.scroll_field.present(settings.scroll_speed)
        self.release_field.present(settings.drag_release)
        self.area_selector.blockSignals(True)
        self.area_selector.setCurrentIndex(max(0, self.area_selector.findData(settings.control_area)))
        self.area_selector.blockSignals(False)
        self.area_edit_button.setEnabled(settings.control_area == 'custom')
