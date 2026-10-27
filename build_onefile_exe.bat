@echo off
setlocal
cd /d "%~dp0"

echo [BUILD] Building reHand one-file EXE with Python 3.12...

set "REHAND_PYTHON=py -3.12"
if exist "%~dp0.venv\Scripts\python.exe" set "REHAND_PYTHON="%~dp0.venv\Scripts\python.exe""

%REHAND_PYTHON% -m PyInstaller --version >nul 2>nul
if errorlevel 1 (
  echo [ERROR] PyInstaller is not installed for Python 3.12.
  echo Install it with: py -3.12 -m pip install pyinstaller
  pause
  exit /b 1
)

%REHAND_PYTHON% -m PyInstaller --noconfirm --clean --distpath "%~dp0dist-clean" --workpath "%~dp0build\clean-baseline" reHand.spec
if errorlevel 1 (
  echo.
  echo [ERROR] Build failed with code %errorlevel%.
  pause
  exit /b %errorlevel%
)

echo.
echo [OK] Build complete. Check:
echo   %~dp0dist-clean
pause
endlocal
