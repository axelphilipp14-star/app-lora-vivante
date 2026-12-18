@echo off
setlocal EnableDelayedExpansion
chcp 65001 >nul
cd /d "%~dp0"

echo ==================================================
echo   App LoRA vivante — Installation Windows 1 clic
echo ==================================================
echo.

REM 1. Trouver Python 3.11+
set "PY_CMD="
for %%P in ("py -3.12" "py -3.11" "py -3" "python") do (
  %%~P -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>&1
  if !errorlevel! == 0 (
    set "PY_CMD=%%~P"
    goto :found_py
  )
)

echo [Erreur] Python 3.11 ou plus recent est requis.
echo Telecharge Python sur https://www.python.org/downloads/ (coche "Add python.exe to PATH").
pause
exit /b 1

:found_py
echo [1/4] Python detecte : %PY_CMD%

REM 2. Creer .venv si absent
if not exist ".venv\Scripts\python.exe" (
  echo [2/4] Creation de l'environnement virtuel .venv...
  %PY_CMD% -m venv .venv
  if errorlevel 1 (
    echo [Erreur] Impossible de creer .venv.
    pause
    exit /b 1
  )
) else (
  echo [2/4] Environnement .venv deja present.
)

REM 3. Detecter GPU Nvidia et installer les paquets adaptes
".venv\Scripts\python.exe" -m pip install --upgrade pip >nul

nvidia-smi >nul 2>&1
if %errorlevel% == 0 (
  echo [3/4] GPU Nvidia detecte : installation de PyTorch CUDA + LoRA local...
  ".venv\Scripts\python.exe" -m pip install torch --index-url https://download.pytorch.org/whl/cu124
  ".venv\Scripts\python.exe" -m pip install -r requirements-cuda.txt
) else (
  echo [3/4] Aucun GPU Nvidia detecte : installation legere ^(mode Kaggle T4 + 3D + Labo^)...
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
)

if errorlevel 1 (
  echo [Erreur] L'installation des paquets a echoue.
  pause
  exit /b 1
)

echo.
echo [4/4] Installation terminee ! Demarrage d'App LoRA vivante...
echo Pour les prochaines fois, double-clique sur lancer_windows.bat.
echo.
".venv\Scripts\python.exe" studio\server.py --host 0.0.0.0 --port 8780
pause
