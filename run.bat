@echo off
setlocal
cd /d "%~dp0"
if not exist "%~dp0dist\reHand.exe" (
  echo [ERROR] dist\reHand.exe was not found.
  echo Build it with build_onefile_exe.bat or use run_without_build.bat.
  pause
  exit /b 1
)
start "" "%~dp0dist\reHand.exe" --visible-contact
endlocal
