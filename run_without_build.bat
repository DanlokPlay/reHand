@echo off
setlocal
cd /d "%~dp0"

echo [RUN] Starting reHand from source...
if exist "%~dp0.venv\Scripts\python.exe" (
  "%~dp0.venv\Scripts\python.exe" main.py --visible-contact
) else (
  py -3.12 main.py --visible-contact
)

if errorlevel 1 (
  echo.
  echo [ERROR] Program exited with code %errorlevel%.
  echo [TIP] Install dependencies for Python 3.12: py -3.12 -m pip install -r req.txt
  pause
  exit /b %errorlevel%
)

endlocal
