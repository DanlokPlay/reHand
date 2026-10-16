from collections import Counter
from types import SimpleNamespace

from PySide6.QtWidgets import QHBoxLayout, QPushButton, QVBoxLayout, QWidget

from rehand.config import ControlArea
from rehand.ui.dialogs import SettingsDialog, button, label
from rehand.ui.widgets import VideoWidget
from experiments.selective_redetection.live_ui import LiveTestDialog


class RoleSettingsDialog(SettingsDialog):
    def __init__(self, service, parent=None):
        super().__init__(service,parent)
        self.source.setCurrentIndex(self.source.findData(service.role))
        self.source.setEnabled(False)


class PhoneVideo(VideoWidget):
    def present(self, snapshot, settings):
        # This view observes gestures; its virtual cursor is not the task cursor.
        super().present(snapshot,SimpleNamespace(inverse_x=settings.inverse_x,
            skeleton=settings.skeleton,active_control_area=ControlArea(0,1,0,1)))


class DualCameraDialog(LiveTestDialog):
    def __init__(self, pair, parent=None, **kwargs):
        self.pair, self.secondary = pair, pair.phone
        self.event_cursors, self.event_mice, self.event_counts = {}, {}, {}
        super().__init__(pair.local,parent,**kwargs)
        self.setWindowTitle('reHand · Два ракурса')
        self.setMinimumSize(900,640)
        self.resize(1180,800)
        for widget in self.findChildren(QPushButton):
            if widget.text() == 'Источник':widget.setText('Встроенная')
        container = QWidget()
        columns = QHBoxLayout(container)
        columns.setContentsMargins(0,0,0,0)
        self.layout().replaceWidget(self.video,container)
        self.layout().removeWidget(self.metrics)
        local = QVBoxLayout()
        local_heading=label('Встроенная · курсор и действия','muted')
        local_heading.setMinimumHeight(32)
        local.addWidget(local_heading)
        local.addWidget(self.video,1)
        local.addWidget(self.metrics)
        self.local_actions = label('','muted')
        self.local_actions.setWordWrap(True)
        local.addWidget(self.local_actions)
        columns.addLayout(local,1)
        phone = QVBoxLayout()
        heading = QHBoxLayout()
        heading.addWidget(label('Телефон · второй ракурс','muted'))
        heading.addStretch()
        heading.addWidget(button('Телефон',lambda:self.configure(self.secondary),'quiet'))
        phone.addLayout(heading)
        self.secondary_video = PhoneVideo()
        phone.addWidget(self.secondary_video,1)
        self.secondary_metrics = label('','muted')
        phone.addWidget(self.secondary_metrics)
        self.phone_actions = label('','muted')
        self.phone_actions.setWordWrap(True)
        phone.addWidget(self.phone_actions)
        self.phone_reason = label('','muted')
        self.phone_reason.setWordWrap(True)
        phone.addWidget(self.phone_reason)
        columns.addLayout(phone,1)
        note = label('Ракурсы работают отдельно. Задания и курсор — от встроенной камеры.','muted')
        note.setWordWrap(True)
        self.layout().addWidget(note)
        self.refresh_state()

    def change_mode(self):
        self.secondary.set_mode(self.mode_selector.currentData())
        super().change_mode()

    def reset_task(self,*args,**kwargs):
        super().reset_task(*args,**kwargs)
        if self.secondary.virtual:
            self.secondary.virtual.release_all()
            self.secondary.virtual.discard_history()
        # Reset the recognizer too: a middle pinch started before Repeat must
        # not complete into a fresh counter after that boundary.
        self.secondary.set_mode(self.service.mode)
        self.event_cursors.clear()
        self.event_mice.clear()
        self.event_counts.clear()

    def show_settings(self):
        self.configure(self.service)

    def configure(self, selected):
        self.configuring = True
        for service in self.pair.services:
            service.begin_configuration()
        try:
            RoleSettingsDialog(selected,self).exec()
        finally:
            for service in self.pair.services:
                service.end_configuration()
                service.end_test()
            self.configuring = False
            self.reset_task()

    def events_text(self, service):
        mouse = service.virtual
        if mouse is not self.event_mice.get(service):
            self.event_mice[service] = mouse
            self.event_cursors[service] = 0
            self.event_counts[service] = Counter()
        counts = self.event_counts.setdefault(service,Counter())
        if mouse:
            for event in mouse.since(self.event_cursors.get(service,0)):
                self.event_cursors[service] = event.sequence
                counts[event.type] += 1
        state = service.latest()
        action = 'Захват' if state.pressed else 'Пауза' if not state.enabled else 'Рука не видна' if state.tracking == 'LOST' else state.action or 'Ладонь видна'
        if service.pipeline and service.pipeline.middle.output.locked:
            action = 'Щипок средним'
        return f'{action}   ·   Клики {counts["click"]}   ·   Двойные {counts["double_click"]}   ·   Захваты {counts["left_down"]}'

    @staticmethod
    def startup_reason(service, state):
        if state.error or state.input_error:
            return state.error or state.input_error
        if state.frame is None:
            return state.stage
        if service.pipeline is None or service.pipeline.last_result_at is None:
            return 'Загружаем распознавание'
        return state.stage if not state.ready else ''

    def refresh_state(self):
        super().refresh_state()
        if not hasattr(self,'secondary_video'):
            return
        local=self.service.latest()
        self.metrics.setText(f'Камера {local.camera_fps:.0f} FPS   ·   Распознавание {local.model_fps:.0f} FPS')
        local_startup=self.startup_reason(self.service,local)
        if local_startup:self.reason.setText(local_startup)
        state = self.secondary.latest()
        if state.ready and not state.testing and not self.configuring and not self.secondary.closed:
            self.secondary.begin_test()
            state = self.secondary.latest()
        self.secondary_video.present(state,self.secondary.settings)
        self.secondary_metrics.setText(f'Камера {state.camera_fps:.0f} FPS   ·   Распознавание {state.model_fps:.0f} FPS')
        self.local_actions.setText(self.events_text(self.service))
        self.phone_actions.setText(self.events_text(self.secondary))
        self.phone_reason.setText(self.startup_reason(self.secondary,state) or ('Рука не видна' if state.tracking == 'LOST' else ''))

    def finish_test(self):
        super().finish_test()
        self.secondary.end_test()
        self.pair.close()
