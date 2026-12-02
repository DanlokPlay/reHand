"""Locate the matching portable runtime and wait for Android authorization."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

from ..clock import monotonic


NO_WINDOW = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
# Even `adb devices` starts a missing daemon. Windows can need over five
# seconds before its startup ACK; killing the client at 3-4 s aborts the server.
ADB_STARTUP_TIMEOUT = 15


def find_scrcpy_executable():
    root = Path(getattr(sys, '_MEIPASS', Path(__file__).resolve().parents[2]))
    candidates = [os.environ.get('SCRCPY_PATH'), root/'runtime/scrcpy/scrcpy.exe',
                  root/'assets/scrcpy/scrcpy.exe', shutil.which('scrcpy'), Path('C:/scrcpy/scrcpy.exe')]
    downloads = Path.home()/'Downloads'
    if downloads.is_dir():
        candidates.extend((*downloads.glob('scrcpy*/scrcpy.exe'), *downloads.glob('scrcpy*/scrcpy*/scrcpy.exe')))
    return next((str(p) for p in candidates if p and Path(p).is_file()), None)


def find_adb_executable():
    executable = find_scrcpy_executable()
    bundled = Path(executable).parent/'adb.exe' if executable else None
    return str(bundled) if bundled and bundled.is_file() else shutil.which('adb')


def device_states(adb):
    output = subprocess.check_output([adb, 'devices'], text=True, encoding='utf-8', errors='replace',
                                    stderr=subprocess.STDOUT, timeout=ADB_STARTUP_TIMEOUT, creationflags=NO_WINDOW)
    return [(parts[0], parts[1]) for line in output.splitlines()
            if len(parts := line.split()) >= 2 and parts[1] in ('device', 'unauthorized', 'offline')]


def wait_for_device(adb, canceled, wait, progress, *, timeout=30, clock=monotonic):
    if canceled():
        raise RuntimeError('Подключение телефона отменено')
    progress('Запускаем ADB…')
    subprocess.check_output([adb, 'start-server'], stderr=subprocess.STDOUT,
                            timeout=ADB_STARTUP_TIMEOUT, creationflags=NO_WINDOW)
    deadline, reconnected = clock()+timeout, set()
    while not canceled() and clock() < deadline:
        states = device_states(adb)
        if len(states) > 1:
            raise RuntimeError('Подключено несколько устройств ADB. Оставьте нужный телефон')
        if states:
            serial, state = states[0]
            if state == 'device':
                return serial
            progress('Разблокируйте телефон и разрешите отладку по USB' if state == 'unauthorized'
                     else 'Ожидаем готовность телефона')
            if state == 'unauthorized' and serial not in reconnected:
                reconnected.add(serial)
                try:
                    subprocess.check_output([adb, '-s', serial, 'reconnect'], stderr=subprocess.STDOUT,
                                            timeout=3, creationflags=NO_WINDOW)
                except subprocess.SubprocessError:
                    pass
        else:
            progress('Подключите телефон по USB и включите USB-отладку')
        wait(.25)
    if canceled():
        raise RuntimeError('Подключение телефона отменено')
    raise RuntimeError('Не получено разрешение телефона. Разблокируйте его и разрешите USB-отладку')
