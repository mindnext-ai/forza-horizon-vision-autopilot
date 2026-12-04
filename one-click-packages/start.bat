@echo off
chcp 65001 >nul 2>&1
setlocal enabledelayedexpansion
title Forza VisionAI - Original FH4 Launcher

:: ============================================================
::  start.bat - Original GitHub source (FH4 adapted)
::  V2 enhanced version archived at archive\v2_2026-08-05
::  V3 (CBAM + VLA + safety) added 2026-08-07: options 4-6
::  V4 (VLA attention + trajectories + world model) added 2026-08-11: options 7-8
:: ============================================================

set "PACK_DIR=%~dp0"
if "!PACK_DIR:~-1!"=="\" set "PACK_DIR=!PACK_DIR:~0,-1!"
set "PROJECT_ROOT=!PACK_DIR!\.."
set "SCRIPTS_DIR=!PROJECT_ROOT!\forza-visionai-research"
set "MODELS_DIR=!PROJECT_ROOT!\data\models\run"
set "MODELS_DIR_V3=!PROJECT_ROOT!\data\models\run_v3"
set "MODELS_DIR_V4=!PROJECT_ROOT!\data\models\run_v4"
set "PY_ENV=D:\anaconda\envs\forza-visionai\python.exe"
if exist "!PY_ENV!" (
    set "PYTHON_CMD=!PY_ENV!"
) else (
    set "PYTHON_CMD=python"
)

:menu
echo ==========================================================
echo   Forza VisionAI - Original GitHub source (FH4 adapted)
echo ==========================================================
echo.
echo   [1] Original drive (broadcast + overlay)
echo   [2] Original drive (broadcast only)
echo   [3] Data collection (collect_data.py)
echo   [4] V3 drive (run_v3, broadcast + overlay)
echo   [5] V3 drive (original weights, broadcast + overlay)
echo   [6] V3 drive (run_v3, broadcast only)
echo   [7] V4 drive (run_v4, broadcast + overlay)
echo   [8] V4 drive (original weights, broadcast + overlay)
echo   [Q] Quit
echo.
set "choice="
set /p "choice=Enter choice [1-8/Q]: "
if "!choice: =!"=="" (
    echo [WARN] no input received, exiting.
    goto :quit
)
if /i "!choice: =!"=="1" goto :drive_full
if /i "!choice: =!"=="2" goto :drive_basic
if /i "!choice: =!"=="3" goto :collect
if /i "!choice: =!"=="4" goto :drive_v3_runv3
if /i "!choice: =!"=="5" goto :drive_v3_legacy
if /i "!choice: =!"=="6" goto :drive_v3_basic
if /i "!choice: =!"=="7" goto :drive_v4_runv4
if /i "!choice: =!"=="8" goto :drive_v4_legacy
if /i "!choice: =!"=="Q" goto :quit
echo Invalid choice, try again.
echo.
goto :menu

:drive_full
echo.
echo Starting original drive (FH4, broadcast + overlay) ...
echo   - model: !MODELS_DIR!\model_30.pt
echo   - F9 toggles AI, F2-F8 overlay camera, Ctrl+C quit
echo.
cd /d "!SCRIPTS_DIR!"
%PYTHON_CMD% drive.py --model-dir ../data/models/run --broadcast --overlay
goto :after

:drive_basic
echo.
echo Starting original drive (FH4, broadcast) ...
echo.
cd /d "!SCRIPTS_DIR!"
%PYTHON_CMD% drive.py --model-dir ../data/models/run --broadcast
goto :after

:collect
echo.
echo Starting data collection (FH4) ...
echo.
cd /d "!SCRIPTS_DIR!"
%PYTHON_CMD% collect_data.py
goto :after

:drive_v3_runv3
echo.
echo Starting V3 drive (run_v3 weights, broadcast + overlay) ...
echo   - model: !MODELS_DIR_V3! (model_v3_*.pt)
echo   - F9 AI toggle, F10/F11 command, F12 blue line, Ctrl+C quit
echo.
cd /d "!SCRIPTS_DIR!"
%PYTHON_CMD% drive_v3.py --model-dir ../data/models/run_v3 --broadcast --overlay
goto :after

:drive_v3_legacy
echo.
echo Starting V3 drive (original weights, broadcast + overlay) ...
echo   - model: !MODELS_DIR! (model_30.pt)
echo   - CBAM/VLA identity init, safety pipeline enabled
echo.
cd /d "!SCRIPTS_DIR!"
%PYTHON_CMD% drive_v3.py --model-dir ../data/models/run --broadcast --overlay
goto :after

:drive_v3_basic
echo.
echo Starting V3 drive (run_v3 weights, broadcast only) ...
echo.
cd /d "!SCRIPTS_DIR!"
%PYTHON_CMD% drive_v3.py --model-dir ../data/models/run_v3 --broadcast
goto :after

:drive_v4_runv4
echo.
echo Starting V4 drive (run_v4 weights, broadcast + overlay) ...
echo   - model: !MODELS_DIR_V4! (model_v4_*.pt)
echo   - VLA attention + 8 candidates + world model + safety field
echo   - F9 AI toggle, F10/F11 command, F12 blue line, Ctrl+C quit
echo.
cd /d "!SCRIPTS_DIR!"
%PYTHON_CMD% drive_v4.py --model-dir ../data/models/run_v4 --broadcast --overlay
goto :after

:drive_v4_legacy
echo.
echo Starting V4 drive (original weights, broadcast + overlay) ...
echo   - model: !MODELS_DIR! (model_30.pt)
echo   - V4 new modules identity init, safety field + world model enabled
echo.
cd /d "!SCRIPTS_DIR!"
%PYTHON_CMD% drive_v4.py --model-dir ../data/models/run --broadcast --overlay
goto :after

:after
echo.
echo ==========================================================
if !errorlevel! neq 0 (
    echo [ERROR] exited with code !errorlevel!
) else (
    echo [OK] finished.
)
echo ==========================================================
echo.
pause
goto :menu

:quit
echo.
echo Bye!
echo.
pause
endlocal
exit /b 0
