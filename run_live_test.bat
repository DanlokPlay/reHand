@echo off
setlocal
cd /d "%~dp0"
if exist "dist\reHand-live-test.exe" (
  start "" "dist\reHand-live-test.exe"
) else (
  py -3.12 -m experiments.selective_redetection.launch
  if errorlevel 1 pause
)
endlocal
