@echo off
chcp 65001 >nul 2>&1
setlocal enabledelayedexpansion
title Forza VisionAI V2 - Inference Launcher

:: ============================================================
::  start.bat - Forza VisionAI V2 one-click inference launcher
::  ASCII-only (cmd parser safety). Chinese output comes from
::  check_env.py / drive.py.
:: ============================================================

set "PACK_DIR=%~dp0"
if "!PACK_DIR:~-1!"=="\" set "PACK_DIR=!PACK_DIR:~0,-1!"
set "PROJECT_ROOT=!PACK_DIR!\.."
set "SCRIPTS_DIR=!PROJECT_ROOT!\forza-visionai-research"
set "DATA_DIR=!PROJECT_ROOT!\data"
set "MODELS_DIR=!DATA_DIR!\models\run_v2"
set "LEGACY_MODELS_DIR=!DATA_DIR!\models\run"
set "VLA_LAUNCHES=0"

:: ---- config.ini defaults ----
set "CFG_MODEL_DIR=..\data\models\run_v2"
set "CFG_LEGACY_MODEL_DIR=..\data\models\run"
set "CFG_STEER_CALIB=..\data\steer_calibration.json"
set "CFG_CONTROL_HZ=30"
set "CFG_TELEMETRY_PORT=5606"
set "CFG_TOGGLE_KEY=f9"
set "CFG_COMMAND=follow the racing line"
set "CFG_BROADCAST_PORT=8777"
set "CFG_SECTION="
if exist "!PACK_DIR!\config.ini" (
    for /f "usebackq tokens=1,* delims==" %%a in ("!PACK_DIR!\config.ini") do (
        set "CFG_LINE=%%a"
        if "!CFG_LINE:~0,1!"=="[" (
            set "CFG_SECTION=!CFG_LINE:~1,-1!"
        ) else if not "%%b"=="" (
            if /i "!CFG_SECTION!"=="paths" (
                if /i "%%a"=="model_dir" set "CFG_MODEL_DIR=%%b"
                if /i "%%a"=="legacy_model_dir" set "CFG_LEGACY_MODEL_DIR=%%b"
                if /i "%%a"=="steer_calib" set "CFG_STEER_CALIB=%%b"
            )
            if /i "!CFG_SECTION!"=="inference" (
                if /i "%%a"=="control_hz" set "CFG_CONTROL_HZ=%%b"
                if /i "%%a"=="telemetry_port" set "CFG_TELEMETRY_PORT=%%b"
                if /i "%%a"=="toggle_key" set "CFG_TOGGLE_KEY=%%b"
                if /i "%%a"=="command" set "CFG_COMMAND=%%b"
                if /i "%%a"=="broadcast_port" set "CFG_BROADCAST_PORT=%%b"
            )
        )
    )
    echo [OK] config.ini loaded
) else (
    echo [WARN] config.ini not found, using defaults
)

echo.
echo ==========================================================
echo   Forza VisionAI V2 - Real-time Driving Launcher
echo ==========================================================
echo.

:: ---- environment checks (check_env.py) ----
python "!PACK_DIR!\check_env.py" --mode infer
echo.

:menu
echo Select inference mode:
echo.
echo   [1] V2 standard   (CBAM+VLA+safety pipeline)
echo   [2] V2 safe mode  (drive at safe speed)
echo   [3] V2 overtake   (overtake the car ahead)
echo   [4] Legacy model  (original DrivingNet weights)
echo   [5] No-CLIP mode  (learnable embedding, low VRAM)
echo   [6] VLA visualization driving (multi-window)
echo   [Q] Quit
echo.
set /p "choice=Enter choice [1-5/Q]: "
if "!choice: =!"=="" (
    echo [WARN] no input received, exiting.
    goto :quit
)
if /i "!choice: =!"=="1" goto :mode_standard
if /i "!choice: =!"=="2" goto :mode_safe
if /i "!choice: =!"=="3" goto :mode_overtake
if /i "!choice: =!"=="4" goto :mode_legacy
if /i "!choice: =!"=="5" goto :mode_noclip
if /i "!choice: =!"=="6" goto :mode_vla_vis
if /i "!choice: =!"=="Q" goto :quit
echo Invalid choice, try again.
echo.
goto :menu

:: ============================================================
:: Mode 1: V2 standard
:: ============================================================
:mode_standard
echo.
echo Starting V2 standard inference (follow the racing line) ...
echo.
cd /d "!SCRIPTS_DIR!"
python drive.py ^
    --model-dir !CFG_MODEL_DIR! ^
    --steer-calib !CFG_STEER_CALIB! ^
    --control-hz !CFG_CONTROL_HZ! ^
    --telemetry-port !CFG_TELEMETRY_PORT! ^
    --toggle-key !CFG_TOGGLE_KEY! ^
    --command "!CFG_COMMAND!" ^
    --broadcast ^
    --broadcast-port !CFG_BROADCAST_PORT!
goto :after_run

:: ============================================================
:: Mode 2: V2 safe mode
:: ============================================================
:mode_safe
echo.
echo Starting V2 safe mode (drive at safe speed) ...
echo.
cd /d "!SCRIPTS_DIR!"
python drive.py ^
    --model-dir !CFG_MODEL_DIR! ^
    --steer-calib !CFG_STEER_CALIB! ^
    --control-hz !CFG_CONTROL_HZ! ^
    --telemetry-port !CFG_TELEMETRY_PORT! ^
    --toggle-key !CFG_TOGGLE_KEY! ^
    --command "drive at safe speed" ^
    --broadcast ^
    --broadcast-port !CFG_BROADCAST_PORT!
goto :after_run

:: ============================================================
:: Mode 3: V2 overtake
:: ============================================================
:mode_overtake
echo.
echo Starting V2 overtake mode (overtake the car ahead) ...
echo.
cd /d "!SCRIPTS_DIR!"
python drive.py ^
    --model-dir !CFG_MODEL_DIR! ^
    --steer-calib !CFG_STEER_CALIB! ^
    --control-hz !CFG_CONTROL_HZ! ^
    --telemetry-port !CFG_TELEMETRY_PORT! ^
    --toggle-key !CFG_TOGGLE_KEY! ^
    --command "overtake the car ahead" ^
    --broadcast ^
    --broadcast-port !CFG_BROADCAST_PORT!
goto :after_run

:: ============================================================
:: Mode 4: legacy model
:: ============================================================
:mode_legacy
echo.
echo Starting legacy original-weights inference ...
echo.
set "LEGACY_CHK=0"
dir /b "!LEGACY_MODELS_DIR!\model_*.pt" >nul 2>&1 && set "LEGACY_CHK=1"
if "!LEGACY_CHK!"=="0" (
    echo [ERROR] no legacy weights found in !LEGACY_MODELS_DIR!
    echo.
    pause
    goto :menu
)
cd /d "!SCRIPTS_DIR!"
python drive.py ^
    --model-dir !CFG_LEGACY_MODEL_DIR! ^
    --steer-calib !CFG_STEER_CALIB! ^
    --control-hz !CFG_CONTROL_HZ! ^
    --telemetry-port !CFG_TELEMETRY_PORT! ^
    --toggle-key !CFG_TOGGLE_KEY! ^
    --command "!CFG_COMMAND!" ^
    --legacy-model ^
    --broadcast ^
    --broadcast-port !CFG_BROADCAST_PORT!
goto :after_run

:: ============================================================
:: Mode 5: no-CLIP
:: ============================================================
:mode_noclip
echo.
echo Starting no-CLIP inference (learnable embedding) ...
echo.
cd /d "!SCRIPTS_DIR!"
python drive.py ^
    --model-dir !CFG_MODEL_DIR! ^
    --steer-calib !CFG_STEER_CALIB! ^
    --control-hz !CFG_CONTROL_HZ! ^
    --telemetry-port !CFG_TELEMETRY_PORT! ^
    --toggle-key !CFG_TOGGLE_KEY! ^
    --command "!CFG_COMMAND!" ^
    --no-clip ^
    --broadcast ^
    --broadcast-port !CFG_BROADCAST_PORT!
goto :after_run

:: ============================================================
:: Mode 6: VLA visualization driving (drive.py + vis_vla.py)
:: ============================================================
:mode_vla_vis
echo.
if !VLA_LAUNCHES! geq 1 (
    echo [WARN] Mode 6 already launched this session.
    echo        Close existing windows first, then restart start.bat if needed.
    pause
    goto :menu
)
set /a VLA_LAUNCHES+=1
echo Starting VLA visualization driving (drive.py --broadcast + vis_cockpit.py) ...
echo.
cd /d "!SCRIPTS_DIR!"

:: --- anti-popup guard: reuse already running processes ---
set "DRIVE_RUNNING=0"
tasklist /v /fi "IMAGENAME eq cmd.exe" /fo csv 2>nul | findstr /i /c:"FH4 VisionAI - Drive" >nul && set "DRIVE_RUNNING=1"
if "!DRIVE_RUNNING!"=="1" (
    echo [OK] drive.py already running, reusing it.
) else (
    start "FH4 VisionAI - Drive" cmd /k python drive.py ^
        --model-dir !CFG_MODEL_DIR! ^
        --steer-calib !CFG_STEER_CALIB! ^
        --control-hz !CFG_CONTROL_HZ! ^
        --telemetry-port !CFG_TELEMETRY_PORT! ^
        --toggle-key !CFG_TOGGLE_KEY! ^
        --command "!CFG_COMMAND!" ^
        --broadcast ^
        --broadcast-port !CFG_BROADCAST_PORT!
)
timeout /t 6 /nobreak >nul 2>&1
set "VIS_RUNNING=0"
tasklist /v /fi "IMAGENAME eq python.exe" /fo csv 2>nul | findstr /i /c:"Cockpit" >nul && set "VIS_RUNNING=1"
if "!VIS_RUNNING!"=="1" (
    echo [WARN] vis_cockpit.py already running, skip launching duplicate.
) else (
    start "FH4 VisionAI - Cockpit Visualization" cmd /k python vis_cockpit.py --url http://127.0.0.1:!CFG_BROADCAST_PORT!/api/stream
)
echo.
echo Visualization windows should now be open (Cockpit / Path / Timeline).
echo Press any key to return to menu.
pause
goto :menu

:: ============================================================
:: after run
:: ============================================================
:after_run
echo.
echo ==========================================================
if !errorlevel! neq 0 (
    echo [ERROR] inference exited with code !errorlevel!
    echo         check model files, ViGEmBus driver, game window
) else (
    echo [OK] inference finished.
)
echo ==========================================================
echo.
pause
goto :menu

:: ============================================================
:: quit
:: ============================================================
:quit
echo.
echo Bye!
echo.
pause
endlocal
exit /b 0
