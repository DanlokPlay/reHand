"""A local camera draft and one explicit connection action."""
from collections import Counter
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QSizePolicy, QVBoxLayout, QWidget
from ..camera_selection import CameraDraft, presets
from .common import SliderField, button, card, label


def combo():
    item = CameraCombo()
    item.setMinimumContentsLength(8)
    item.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
    item.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
    item.setCursor(Qt.PointingHandCursor)
    return item


def data_index(control, value):
    # QVariant compares Python tuple payloads by identity on some Qt versions.
    return next((index for index in range(control.count()) if control.itemData(index) == value), -1)


class CameraCombo(QComboBox):
    def wheelEvent(self, event):
        # Scrolling the settings page must not silently switch the camera.
        if self.view().isVisible():
            super().wheelEvent(event)
        else:
            event.ignore()


class CameraPage(QWidget):
    def __init__(self, service):
        super().__init__()
        self.service, self.catalog = service, service.catalog
        self.draft = CameraDraft(service.settings)
        self._syncing, self._catalog_key, self._device_key = True, None, None
        self._last_inventory = -100
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)
        row = QHBoxLayout()
        self.device_picker = combo()
        self.device_picker.setAccessibleName('Источник видео')
        self.device_picker.currentIndexChanged.connect(self.select_source)
        row.addWidget(self.device_picker, 1)
        self.refresh_button = button('Обновить', self.refresh_inventory, 'quiet')
        self.refresh_button.setToolTip('Обновить список устройств')
        row.addWidget(self.refresh_button)
        source_card, source_layout = card('Камера', compact=True)
        source_layout.addLayout(row)
        self.phone_fields = self.facing = combo()
        self.facing.addItem('Передняя камера', 'front')
        self.facing.addItem('Задняя камера', 'back')
        self.facing.currentIndexChanged.connect(self.select_facing)
        source_layout.addWidget(self.facing)
        self.preset = combo()
        source_layout.addWidget(label('Режим', 'muted'))
        self.preset.setAccessibleName('Режим видео')
        self.preset.currentIndexChanged.connect(self.select_preset)
        source_layout.addWidget(self.preset)
        self.apply_button = button('Подключить', self.apply_camera, 'primary')
        root.addWidget(source_card)
        self.phone_status = label('', 'muted')
        source_layout.addWidget(self.phone_status)
        self.feedback = label('', 'error')
        self.feedback.setWordWrap(True)
        self.restore_button = button('Вернуть рабочий режим', service.restore_source, 'quiet')
        self.cancel_button = button('Отменить', self.cancel_draft, 'quiet')
        self.advanced_panel = QWidget(self)
        advanced = QVBoxLayout(self.advanced_panel)
        advanced.setContentsMargins(0, 0, 0, 0)
        content = source_layout
        self.actual_mode = label('', 'muted')
        content.addWidget(self.actual_mode)
        self.manual_panel = QWidget()
        self.manual_panel.setObjectName('cardBody')
        manual = QVBoxLayout(self.manual_panel)
        manual.setContentsMargins(0, 0, 0, 0)
        manual.addWidget(label('Разрешение', 'muted'))
        self.resolution = combo()
        self.resolution.currentIndexChanged.connect(self.select_resolution)
        manual.addWidget(self.resolution)
        self.fps_label = label('Частота', 'muted')
        manual.addWidget(self.fps_label)
        self.phone_fps = combo()
        for title, value in (('Авто', 0), ('30 FPS', 30), ('60 FPS', 60)):
            self.phone_fps.addItem(title, value)
        self.phone_fps.currentIndexChanged.connect(lambda _: self.manual_change(phone_fps=self.phone_fps.currentData()))
        manual.addWidget(self.phone_fps)
        self.lighting_label = label('Освещение', 'muted')
        manual.addWidget(self.lighting_label)
        self.camera_mode = combo()
        for title, value in (('Автоматически', 'auto'), ('Быстрые движения', 'smooth'), ('Движение и осветление', 'smooth_bright')):
            self.camera_mode.addItem(title, value)
        self.camera_mode.currentIndexChanged.connect(lambda _: self.manual_change(camera_mode=self.camera_mode.currentData()))
        manual.addWidget(self.camera_mode)
        self.probe_button = button('Проверить разрешения', self.probe_modes, 'quiet')
        manual.addWidget(self.probe_button)
        content.addWidget(self.manual_panel)
        content.addWidget(self.feedback)
        actions = QHBoxLayout()
        actions.addWidget(self.apply_button, 1)
        actions.addWidget(self.cancel_button)
        content.addLayout(actions)
        content.addWidget(self.restore_button)
        self.frame_card, content = card('Кадр камеры', compact=True)
        self.zoom_field = SliderField('Масштаб', 50, 400, round(service.settings.phone_zoom*100), self.select_zoom)
        self.zoom_field.slider.setSingleStep(5)
        content.addWidget(self.zoom_field)
        frame_row = QHBoxLayout()
        frame_row.addWidget(button('Масштаб 1×', lambda: self.zoom_field.slider.setValue(100), 'quiet'))
        self.region_button = button('Область кадра', self.show_region, 'quiet')
        frame_row.addWidget(self.region_button)
        content.addLayout(frame_row)
        advanced.addWidget(self.frame_card)
        root.addWidget(self.advanced_panel)
        self.sync_draft()
        self.present(service.latest())

    def refresh_inventory(self, *_):
        self._last_inventory = self.service.clock()
        self.catalog.refresh(self.draft.value.facing, phone=self.draft.value.source == 'scrcpy')

    def showEvent(self, event):
        super().showEvent(event)
        if self.service.clock()-self._last_inventory > 3:
            self.refresh_inventory()

    def fill_devices(self):
        devices, settings = self.catalog.devices, self.draft.value
        key = tuple((d.id, d.name) for d in devices), settings.source, settings.camera_id
        if key == self._device_key:
            return
        self._device_key = key
        self.device_picker.blockSignals(True)
        self.device_picker.clear()
        self.device_picker.addItem('Веб-камера · автоматически', ('camera', ''))
        counts = Counter(device.name for device in devices)
        occurrences = Counter()
        for device in sorted(devices, key=lambda item: (item.is_virtual, item.name.casefold(), item.id)):
            occurrences[device.name] += 1
            title = f'{device.name} · {occurrences[device.name]}' if counts[device.name] > 1 else device.name
            if device.is_virtual:
                title += ' · виртуальная'
            self.device_picker.addItem(title, ('camera', device.id))
            self.device_picker.setItemData(self.device_picker.count()-1, device.name, Qt.ToolTipRole)
        self.device_picker.addItem('Телефон Android', ('scrcpy', ''))
        selected = (settings.source, settings.camera_id if settings.source == 'camera' else '')
        if data_index(self.device_picker, selected) < 0:
            self.device_picker.addItem('Сохранённая камера · недоступна', selected)
        self.device_picker.setCurrentIndex(max(0, data_index(self.device_picker, selected)))
        self.device_picker.blockSignals(False)

    def fill_modes(self):
        settings = self.draft.value
        records, sizes = self.catalog.records(settings), self.catalog.sizes(settings)
        self._presets = presets(settings, records, sizes, self.catalog.capabilities(settings.facing))
        self.preset.blockSignals(True)
        self.preset.clear()
        for option in self._presets:
            self.preset.addItem(option.title, option.key)
        selected = self.preset.findData(settings.video_preset)
        self.preset.setCurrentIndex(selected if selected >= 0 else self.preset.findData('manual'))
        self.preset.blockSignals(False)
        resolution = settings.phone_resolution if settings.source == 'scrcpy' else settings.resolution
        self.resolution.blockSignals(True)
        self.resolution.clear()
        self.resolution.addItem('Автоматически', None)
        for size in tuple(dict.fromkeys((*sizes, *((resolution,) if resolution else ())))):
            known = [r for r in records if (r.width, r.height) == size]
            self.resolution.addItem(f'{size[0]} × {size[1]}', size)
            if known:
                detail = next((f'Измерено {r.measured:.0f} FPS' for r in known if r.success), known[0].reason)
                self.resolution.setItemData(self.resolution.count()-1, detail, Qt.ToolTipRole)
        self.resolution.setCurrentIndex(max(0, data_index(self.resolution, resolution)))
        self.resolution.blockSignals(False)

    def sync_draft(self):
        self._syncing = True
        settings = self.draft.value
        self.fill_devices()
        self.fill_modes()
        for control, value in ((self.facing, settings.facing), (self.phone_fps, settings.phone_fps), (self.camera_mode, settings.camera_mode)):
            control.setCurrentIndex(max(0, control.findData(value)))
        self.zoom_field.present(round(settings.phone_zoom*100))
        self.zoom_field.value_label.setText(f'{settings.phone_zoom:g}×')
        phone = settings.source == 'scrcpy'
        self.phone_fields.setVisible(phone)
        self.frame_card.setVisible(phone)
        self.phone_fps.setVisible(phone)
        self.fps_label.setVisible(phone)
        for item in (self.camera_mode, self.lighting_label, self.probe_button):
            item.setVisible(not phone)
        self._syncing = False

    def select_source(self, *_):
        if self._syncing or self.device_picker.currentData() is None:
            return
        source, camera_id = self.device_picker.currentData()
        self.draft.update(source=source, **({'camera_id': camera_id} if source == 'camera' else {}))
        self.draft.choose(presets(self.draft.value)[0])
        self.sync_draft()
        self.apply_camera(allow_busy=True)
        if self.isVisible():
            self.refresh_inventory()

    def select_facing(self, *_):
        if not self._syncing:
            self.draft.update(facing=self.facing.currentData(), phone_resolution=None, video_preset='auto')
            self.sync_draft()
            self.apply_camera(allow_busy=True)
            if self.isVisible():
                self.refresh_inventory()

    def select_preset(self, *_):
        if not self._syncing:
            option = next((p for p in self._presets if p.key == self.preset.currentData()), None)
            if option:
                self.draft.choose(option)
                self.sync_draft()

    def manual_change(self, **changes):
        if not self._syncing:
            self.draft.update(video_preset='manual', **changes)
            self.sync_draft()

    def select_resolution(self, *_):
        self.manual_change(**{'phone_resolution' if self.draft.value.source == 'scrcpy' else 'resolution': self.resolution.currentData()})

    def select_zoom(self, value):
        if not self._syncing:
            self.draft.update(phone_zoom=value/100)
            self.zoom_field.value_label.setText(f'{value/100:g}×')

    def cancel_draft(self):
        self.draft = CameraDraft(self.service.settings)
        self.sync_draft()

    def apply_camera(self, *_, allow_busy=False):
        if allow_busy or not self.service.connecting:
            self.service.apply_camera(self.draft.changes())
            self.draft = CameraDraft(self.service.settings)
            self.present(self.service.latest())

    def probe_modes(self):
        if not self.service.connecting:
            self.service.apply_camera(self.draft.changes(), probe=True)

    def show_region(self):
        if getattr(self,'_region_dialog',None) is not None:
            self._region_dialog.raise_()
            return
        connected = self.service.connected_settings
        if connected and connected.source == 'scrcpy' and connected.facing == self.draft.value.facing and self.service.latest().ready:
            from .camera_region import CameraRegionDialog
            dialog = CameraRegionDialog(self.service,self.advanced_panel)
            self._region_dialog = dialog
            def finished():
                self._region_dialog = None
                dialog.deleteLater()
            dialog.finished.connect(finished)
            dialog.open()

    def close_editor(self):
        if getattr(self,'_region_dialog',None) is not None:
            self._region_dialog.close()

    def present(self, state):
        if not self.draft.dirty and self.service.settings != self.draft.base:
            self.draft = CameraDraft(self.service.settings)
            self.sync_draft()
        inventory = self.catalog.latest()
        key = inventory.revision, self.catalog.devices, self.catalog.records(self.draft.value)
        if key != self._catalog_key:
            self._catalog_key = key
            self._syncing = True
            self.fill_devices()
            self.fill_modes()
            self._syncing = False
        self.refresh_button.setEnabled(not inventory.busy)
        phone = self.draft.value.source == 'scrcpy'
        messages = {'unknown': 'Подключите телефон по USB', 'disconnected': 'Подключите телефон по USB',
                    'authorized': 'Телефон подключён', 'unauthorized': 'Разрешите USB-отладку на телефоне',
                    'offline': 'Разблокируйте и переподключите телефон', 'multiple': 'Оставьте подключённым один телефон'}
        self.phone_status.setVisible(phone)
        self.phone_status.setText('Проверяем подключение…' if inventory.busy else messages.get(inventory.phone_state, ''))
        self.feedback.setText(state.error or state.input_error or state.notice or inventory.error or (state.stage if self.service.connecting else ''))
        self.feedback.setVisible(bool(self.feedback.text()))
        self.restore_button.setVisible(bool(state.error and self.service.can_restore_source))
        self.cancel_button.setVisible(self.draft.dirty)
        busy = self.service.connecting
        self.apply_button.setText('Подключение…' if busy else 'Применить' if state.ready and self.draft.dirty else 'Подключено' if state.ready else 'Повторить' if state.error else 'Подключить')
        self.apply_button.setEnabled(not busy and (self.draft.dirty or not state.ready))
        self.apply_button.setVisible(self.draft.dirty or not state.ready)
        self.probe_button.setEnabled(not busy)
        connected = self.service.connected_settings
        self.region_button.setEnabled(bool(state.ready and connected and connected.source == 'scrcpy' and connected.facing == self.draft.value.facing))
        size = state.source_size
        self.actual_mode.setText(f'Сейчас: {size[0]} × {size[1]} · {state.camera_fps:.0f} FPS' if size else '')
        self.actual_mode.setVisible(bool(size))
        if phone and not state.enabled and self.isVisible() and inventory.phone_state != 'authorized' and not inventory.busy and self.service.clock()-self._last_inventory > 5:
            self.refresh_inventory()
