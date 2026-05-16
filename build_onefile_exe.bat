@echo off
setlocal
cd /d "%~dp0"

echo [BUILD] Building one-file EXE from eyeProgram.spec with Python 3.12...

py -3.12 -m PyInstaller --version >nul 2>nul
if errorlevel 1 (
  echo [ERROR] PyInstaller is not installed for Python 3.12.
  echo Install it with: py -3.12 -m pip install pyinstaller
  pause
  exit /b 1
)

py -3.12 -m PyInstaller --noconfirm --clean eyeProgram.spec
if errorlevel 1 (
  echo.
  echo [ERROR] Build failed with code %errorlevel%.
  pause
  exit /b %errorlevel%
)

echo.
echo [OK] Build complete. Check:
echo   %~dp0dist
pause
endlocal
