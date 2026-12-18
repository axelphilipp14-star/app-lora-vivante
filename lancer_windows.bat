@echo off
chcp 65001 >nul
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo Premiere ouverture : lancement de install_windows.bat...
  call install_windows.bat
  exit /b %errorlevel%
)

echo [App LoRA vivante] Demarrage sur http://127.0.0.1:8780/ ...
".venv\Scripts\python.exe" studio\server.py --host 0.0.0.0 --port 8780
pause
