"""Own cancellable device inventory jobs; widgets only consume snapshots."""
from dataclasses import dataclass, replace
import threading


@dataclass(frozen=True)
class CatalogSnapshot:
    revision: int = 0
    busy: bool = False
    phone_state: str = 'unknown'
    error: str = ''
    facing: str = 'front'


class CameraCatalog:
    def __init__(self, sources):
        self.sources = sources
        self.lock = threading.RLock()
        self._read_lock = threading.Lock()
        self._snapshot = CatalogSnapshot()
        self._cancel = threading.Event()
        self._closed = False
        self._workers = []

    def latest(self):
        return self._snapshot

    @property
    def devices(self):
        return tuple(self.sources.devices)

    def sizes(self, settings):
        if settings.source == 'scrcpy':
            return getattr(self.sources, 'phone_sizes', lambda facing: ())(settings.facing)
        return tuple((m.width, m.height) for m in self.sources.formats(settings.camera_id))

    def records(self, settings):
        return getattr(self.sources, 'mode_records', lambda settings: ())(settings)

    def capabilities(self, facing):
        return getattr(self.sources, 'phone_capabilities', lambda facing: None)(facing)

    def refresh(self, facing='front', *, phone=False):
        with self.lock:
            if self._closed:
                return
            self._cancel.set()
            self._cancel = cancel = threading.Event()
            self._snapshot = replace(self._snapshot, revision=self._snapshot.revision+1, busy=True, error='', facing=facing)
        def read():
            state, error = self._snapshot.phone_state, ''
            try:
                # Keep device queries serial, including a superseded query that
                # is still finishing its bounded subprocess call.
                with self._read_lock:
                    if cancel.is_set():
                        return
                    refresh = getattr(self.sources, 'refresh', None)
                    if refresh is not None and not phone:
                        refresh()
                    inspect = getattr(self.sources, 'phone_devices', None) if phone else None
                    if inspect is not None and not cancel.is_set():
                        devices = inspect()
                        state = ('multiple' if len(devices) > 1 else
                                 {'device': 'authorized', 'unauthorized': 'unauthorized', 'offline': 'offline'}.get(devices[0][1], 'offline')
                                 if devices else 'disconnected')
                        if state == 'authorized' and not cancel.is_set():
                            self.sources.refresh_phone(facing, cancel)
                    elif phone and inspect is None:
                        state = 'disconnected'
            except Exception as failure:
                error = str(failure)
            with self.lock:
                if not self._closed and not cancel.is_set() and self._cancel is cancel:
                    self._snapshot = CatalogSnapshot(self._snapshot.revision+1, False, state, error, facing)
        worker = threading.Thread(target=read, name='camera-catalog', daemon=True)
        with self.lock:
            self._workers = [w for w in self._workers if w.is_alive()]+[worker]
            worker.start()

    def close(self):
        with self.lock:
            self._closed = True
            self._cancel.set()
        self.wait_closed(.15)

    def wait_closed(self, timeout):
        from .clock import monotonic
        deadline = monotonic()+timeout
        for worker in self._workers:
            if worker is not threading.current_thread():
                worker.join(max(0, deadline-monotonic()))
        return all(not worker.is_alive() for worker in self._workers)
