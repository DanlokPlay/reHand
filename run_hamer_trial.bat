@echo off
setlocal
cd /d "%~dp0"
if not exist "%~dp0dist-hamer\reHand-HaMeR.exe" (
  echo [ERROR] Build the trial first: py -3.12 tools\build_hamer_trial.py
  pause
  exit /b 1
)
start "" "%~dp0dist-hamer\reHand-HaMeR.exe"
endlocal
