"""Sample the evaluator process tree and optional device-wide NVIDIA memory."""
import ctypes
import os
import threading
import time

import psutil


class NvidiaMemory:
    class Info(ctypes.Structure):
        _fields_ = [('total', ctypes.c_ulonglong), ('free', ctypes.c_ulonglong),
                    ('used', ctypes.c_ulonglong)]

    def __init__(self):
        self.api = self.handle = None
        self.error = None
        for name in ('nvml.dll', 'C:/Windows/System32/nvml.dll'):
            try:
                api = ctypes.WinDLL(name)
                if api.nvmlInit_v2() != 0:
                    continue
                handle = ctypes.c_void_p()
                api.nvmlDeviceGetHandleByIndex_v2.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)]
                api.nvmlDeviceGetMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(self.Info)]
                if api.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(handle)) != 0:
                    api.nvmlShutdown()
                    continue
                self.api, self.handle = api, handle
                break
            except (OSError, AttributeError) as error:
                self.error = str(error)

    def used_mib(self):
        if self.api is None:
            return None
        info = self.Info()
        if self.api.nvmlDeviceGetMemoryInfo(self.handle, ctypes.byref(info)) != 0:
            return None
        return info.used/1024**2

    def close(self):
        if self.api is not None:
            self.api.nvmlShutdown()


class ResourceSampler:
    def __init__(self):
        self.process = psutil.Process()
        self.gpu = NvidiaMemory()
        self.samples = []
        self.phase = 'startup'
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def tree(self):
        try:
            return [self.process, *self.process.children(recursive=True)]
        except psutil.Error:
            return [self.process]

    def cpu_seconds(self):
        value = 0.
        for process in self.tree():
            try:
                t = process.cpu_times()
                value += t.user+t.system
            except psutil.Error:
                pass
        return value

    def _run(self):
        while not self.stop.is_set():
            rss = 0
            for process in self.tree():
                try:
                    rss += process.memory_info().rss
                except psutil.Error:
                    pass
            self.samples.append(dict(at=time.perf_counter(), phase=self.phase,
                                     tree_rss_mib=rss/1024**2, device_vram_mib=self.gpu.used_mib()))
            self.stop.wait(.25)

    def close(self):
        self.stop.set()
        self.thread.join(2)
        self.gpu.close()
