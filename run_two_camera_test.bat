@echo off
setlocal
cd /d "%~dp0"
if exist "dist\reHand-two-camera-test.exe" (
  start "" "dist\reHand-two-camera-test.exe"
) else (
  py -3.12 -m experiments.dual_camera_probe.launch
  if errorlevel 1 pause
)
endlocal
