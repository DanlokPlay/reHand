# -*- mode: python ; coding: utf-8 -*-

import os
import sys
import hashlib
import json
from pathlib import Path

import PySide6
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

import onnxruntime


# Build helpers may add unrelated native libraries to PATH. Resolve DLLs only
# from the selected Python/Qt installation and Windows, never those helpers.
qt_directory = Path(PySide6.__file__).parent
windows_directory = Path(os.environ.get("SystemRoot", "C:/Windows"))
os.environ["PATH"] = os.pathsep.join(map(str, (
    qt_directory, Path(sys.prefix), Path(sys.prefix) / "Scripts",
    windows_directory / "System32", windows_directory,
)))
qt_runtime_binaries = [
    (str(qt_directory / name), ".")
    for name in (
        "vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll",
        "msvcp140_1.dll", "msvcp140_2.dll", "msvcp140_codecvt_ids.dll",
        "concrt140.dll",
    )
    if (qt_directory / name).is_file()
]


mediapipe_datas = collect_data_files("mediapipe", subdir="modules")
mediapipe_binaries = collect_dynamic_libs("mediapipe")
refiner_binaries = collect_dynamic_libs('onnxruntime')
mediapipe_hiddenimports = [
    "mediapipe.tasks.c",
    "mediapipe.tasks.python.vision.hand_landmarker",
    "cv2_enumerate_cameras",
    "av",
    "rehand.camera.scrcpy",
    'onnxruntime',
    'onnxruntime.capi._pybind_state',
]
runtime_datas = [
    ("assets/hand_landmarker.task", "assets"),
    ('assets/rtmpose_hand5.onnx','assets'),
    ('assets/rtmpose_hand5.json','assets'),
]
refiner_manifest = json.loads(Path('assets/rtmpose_hand5.json').read_text(encoding='utf-8'))
if hashlib.sha256(Path('assets/rtmpose_hand5.onnx').read_bytes()).hexdigest() != refiner_manifest['sha256']:
    raise RuntimeError('RTMPose model checksum mismatch')
runtime_datas.extend(collect_data_files('onnxruntime',includes=['LICENSE','ThirdPartyNotices.txt']))
phone_runtime = Path('assets/scrcpy')
phone_manifest = json.loads((phone_runtime/'manifest.json').read_text(encoding='utf-8'))
for name, expected in phone_manifest['files'].items():
    if hashlib.sha256((phone_runtime/name).read_bytes()).hexdigest() != expected:
        raise RuntimeError(f'Bundled scrcpy checksum mismatch: {name}')
runtime_datas.extend((str(path), 'runtime/scrcpy') for path in phone_runtime.iterdir() if path.is_file())

a = Analysis(
    ["main.py"],
    pathex=[],
    binaries=qt_runtime_binaries + mediapipe_binaries + refiner_binaries,
    datas=mediapipe_datas + runtime_datas,
    hiddenimports=mediapipe_hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["pytest", "tkinter", "PyQt5", "PyQt6", "pykinect2", "comtypes", "pyautogui", "windows_capture", "rehand.gaze", "rehand.kinect",
              'torch','onnxruntime.training','onnxruntime.quantization','onnxruntime.transformers'],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="reHand",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
