from dataclasses import replace

from rehand.clock import monotonic
from rehand.settings import SettingsStore
from experiments.selective_redetection.live_service import LiveService, MemorySettings


class RoleService(LiveService):
    def __init__(self, screen, role, *, settings=None, **kwargs):
        if role not in ('camera', 'scrcpy'):
            raise ValueError(role)
        self.role = role
        settings = settings if settings is not None else SettingsStore().load()
        settings = replace(settings, source=role, skeleton=True)
        super().__init__(screen, store=MemorySettings(settings), **kwargs)

    def set_settings(self, **changes):
        # Prevent both services from accidentally opening the same source when
        # the reused settings dialog applies its complete set of fields.
        changes['source'] = self.role
        super().set_settings(**changes)


class CameraPair:
    def __init__(self, local, phone):
        self.local, self.phone = local, phone
        self.services = (local, phone)

    def start(self):
        for service in self.services:
            service.start()

    def close(self):
        for service in self.services:
            service.close()

    def wait_closed(self, timeout=5):
        deadline = monotonic()+timeout
        results = [s.wait_closed(max(0,deadline-monotonic())) for s in self.services]
        return all(results)
