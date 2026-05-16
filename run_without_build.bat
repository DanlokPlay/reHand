@echo off
setlocal
cd /d "%~dp0"

echo [RUN] Starting eyeProgram from source...
py -3.12 main.py

if errorlevel 1 (
  echo.
  echo [ERROR] Program exited with code %errorlevel%.
  echo [TIP] This project requires MediaPipe Solutions. Python 3.12 is used by default.
  pause
  exit /b %errorlevel%
)

endlocal
