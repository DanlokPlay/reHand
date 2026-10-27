"""App-side subprocess lifecycle and one synchronous shared-memory request."""
from __future__ import annotations

import ctypes
import json
from multiprocessing.shared_memory import SharedMemory
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time

import numpy as np
if os.name == 'nt':
    import win32api
    import win32con
    import win32job


class HamerProcess:
    MAX_BYTES = 1920 * 1920 * 3

    def __init__(self, config_path, log_path, *, startup_timeout=120, cancel_event=None,
                 progress_callback=None):
        self._process = self._memory = self._log = self._job = None
        self._responses = queue.Queue()
        self._closed = False
        self._sequence = 0
        self._cancel_event = cancel_event
        self._progress_callback = progress_callback
        self.startup_stages = []
        config_path = Path(config_path).resolve()
        config = json.loads(config_path.read_text('utf-8-sig'))
        worker = Path(config['worker'])
        if not worker.is_absolute():
            worker = config_path.parent / worker
        for path in (Path(config['python']), worker):
            if not path.is_file():
                raise FileNotFoundError(f'Не найден компонент HaMeR: {path}')
        log_path = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._log = log_path.open('a', encoding='utf8')
            self._memory = SharedMemory(create=True, size=self.MAX_BYTES)
            environment = {k:v for k,v in os.environ.items()
                           if not k.startswith('_PYI') and k != '_MEIPASS2'}
            environment['PYTHONNOUSERSITE'] = '1'
            # A frozen Qt process sets a DLL search directory; external Python
            # must resolve CUDA and its own runtime outside that bundle.
            frozen_windows = os.name == 'nt' and getattr(sys, 'frozen', False)
            if frozen_windows:
                ctypes.windll.kernel32.SetDllDirectoryW(None)
            try:
                self._process = subprocess.Popen(
                    [config['python'], '-u', str(worker), '--config', str(config_path)],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log,
                    text=True, encoding='utf8', bufsize=1, env=environment,
                    cwd=str(worker.parent),
                    creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                if os.name == 'nt':
                    # Windows venv Python is a redirector spawning real Python.
                    # Keep that process tree in a kill-on-close job, including
                    # cleanup if the UI exits unexpectedly during model loading.
                    self._job = win32job.CreateJobObject(None,'')
                    limits = win32job.QueryInformationJobObject(
                        self._job,win32job.JobObjectExtendedLimitInformation)
                    limits['BasicLimitInformation']['LimitFlags'] |= win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
                    win32job.SetInformationJobObject(
                        self._job,win32job.JobObjectExtendedLimitInformation,limits)
                    handle = win32api.OpenProcess(
                        win32con.PROCESS_SET_QUOTA | win32con.PROCESS_TERMINATE,False,self._process.pid)
                    try:
                        win32job.AssignProcessToJobObject(self._job,handle)
                    finally:
                        handle.Close()
            finally:
                if frozen_windows:
                    ctypes.windll.kernel32.SetDllDirectoryW(sys._MEIPASS)
            threading.Thread(target=self._read, name='hamer-protocol', daemon=True).start()
            self.ready = self._receive(startup_timeout)
            if self.ready.get('kind') != 'ready':
                raise RuntimeError('HaMeR worker did not initialize')
        except Exception:
            self.close()
            raise

    def _read(self):
        try:
            for line in self._process.stdout:
                item = json.loads(line)
                if item.get('kind') == 'progress':
                    self.startup_stages.append(item)
                    if self._progress_callback is not None:
                        self._progress_callback(item)
                    continue
                if item.get('kind') == 'ready' and not self._closed:
                    self._log.write('[startup] '+json.dumps(item)+'\n')
                    self._log.flush()
                self._responses.put(item)
        except Exception as error:
            self._responses.put(dict(kind='error', error=f'IPC: {error}'))
        finally:
            self._responses.put(dict(kind='error', error='Процесс HaMeR завершился'))

    def _receive(self, timeout):
        deadline = time.perf_counter()+timeout
        while True:
            if self._cancel_event is not None and self._cancel_event.is_set():
                raise RuntimeError('Запуск HaMeR отменён')
            remaining = deadline-time.perf_counter()
            if remaining <= 0:
                raise TimeoutError('HaMeR не ответил вовремя; см. журнал hamer-worker.log')
            try:
                result = self._responses.get(timeout=min(.2,remaining))
                break
            except queue.Empty:
                continue
        if result.get('kind') == 'error':
            raise RuntimeError(result.get('error', 'Ошибка HaMeR'))
        return result

    def infer(self, frame, box, right):
        if self._closed:
            raise RuntimeError('HaMeR process is closed')
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError('Expected uint8 BGR image')
        if frame.nbytes > self.MAX_BYTES:
            raise ValueError('Frame exceeds HaMeR IPC capacity')
        target = np.ndarray(frame.shape, dtype=np.uint8, buffer=self._memory.buf)
        target[:] = frame
        del target
        self._sequence += 1
        request = dict(kind='infer', id=self._sequence, memory=self._memory.name,
                       shape=list(frame.shape), box=list(map(float, box)), right=bool(right))
        self._process.stdin.write(json.dumps(request)+'\n')
        self._process.stdin.flush()
        result = self._receive(15)
        if result.get('kind') != 'result' or result.get('id') != self._sequence:
            raise RuntimeError('HaMeR returned an out-of-order response')
        return result

    def abort(self):
        """Interrupt a blocked read/inference without waiting on the Qt thread."""
        if self._job is not None:
            self._job.Close()
            self._job = None
        if self._process is not None and self._process.poll() is None:
            try:
                self._process.terminate()
            except OSError:
                pass

    def close(self):
        if self._closed:
            return
        self._closed = True
        self.abort()
        if self._process is not None:
            try:
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait(timeout=5)
            for pipe in (self._process.stdin, self._process.stdout):
                if pipe is not None:
                    try:
                        pipe.close()
                    except OSError:
                        # Windows may report EINVAL/BrokenPipe while flushing
                        # the pipe after the owning process was terminated.
                        # Memory/log cleanup must still run.
                        pass
        if self._memory is not None:
            self._memory.close()
            self._memory.unlink()
        if self._log is not None:
            self._log.close()
