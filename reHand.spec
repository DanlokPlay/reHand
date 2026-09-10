# -*- mode: python ; coding: utf-8 -*-

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules


mediapipe_datas = collect_data_files("mediapipe", subdir="modules")
mediapipe_binaries = collect_dynamic_libs("mediapipe")
mediapipe_hiddenimports = [
    module
    for module in collect_submodules("mediapipe.python.solutions")
    if not module.endswith("_test")
]
mediapipe_hiddenimports.append("mediapipe.tasks.python.vision.hand_landmarker")
mediapipe_hiddenimports.append("cv2_enumerate_cameras")
runtime_datas = [("assets/hand_landmarker.task", "assets")]

a = Analysis(
    ["main.py"],
    pathex=[],
    binaries=mediapipe_binaries,
    datas=mediapipe_datas + runtime_datas,
    hiddenimports=mediapipe_hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["pytest"],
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
