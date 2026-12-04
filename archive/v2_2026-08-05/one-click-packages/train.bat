@echo off
chcp 65001 >nul 2>&1
setlocal enabledelayedexpansion
title Forza VisionAI V2 - Training Launcher

:: ============================================================
::  train.bat - Forza VisionAI V2 one-click training launcher
::  ASCII-only (cmd parser safety). Chinese output comes from
::  check_env.py / check_data.py / train_v2.py.
:: ============================================================

set "PACK_DIR=%~dp0"
if "!PACK_DIR:~-1!"=="\" set "PACK_DIR=!PACK_DIR:~0,-1!"
set "PROJECT_ROOT=!PACK_DIR!\.."
set "SCRIPTS_DIR=!PROJECT_ROOT!\forza-visionai-research"
set "DATA_DIR=!PROJECT_ROOT!\data"
set "DATASET_DIR=!DATA_DIR!\dataset"
set "LEGACY_ABS=!DATA_DIR!\models\run\model_30.pt"

:: ---- config.ini defaults ----
set "CFG_DATASET_DIR=..\data\dataset"
set "CFG_MODELS_V2_DIR=..\data\models\run_v2"
set "CFG_LEGACY_WEIGHTS=..\data\models\run\model_30.pt"
set "CFG_STEER_MAP=..\data\steer_map.json"
set "CFG_EPOCHS=15"
set "CFG_BATCH_SIZE=32"
set "CFG_LR_BACKBONE=5e-5"
set "CFG_LR_NEW=1e-3"
set "CFG_NUM_WORKERS=4"
set "CFG_VAL_FRAC=0.15"
set "CFG_SECTION="
if exist "!PACK_DIR!\config.ini" (
    for /f "usebackq tokens=1,* delims==" %%a in ("!PACK_DIR!\config.ini") do (
        set "CFG_LINE=%%a"
        if "!CFG_LINE:~0,1!"=="[" (
            set "CFG_SECTION=!CFG_LINE:~1,-1!"
        ) else if not "%%b"=="" (
            if /i "!CFG_SECTION!"=="paths" (
                if /i "%%a"=="dataset_dir" set "CFG_DATASET_DIR=%%b"
                if /i "%%a"=="model_dir" set "CFG_MODELS_V2_DIR=%%b"
                if /i "%%a"=="legacy_model_dir" set "CFG_LEGACY_WEIGHTS=%%b\model_30.pt"
                if /i "%%a"=="steer_map" set "CFG_STEER_MAP=%%b"
            )
            if /i "!CFG_SECTION!"=="training" (
                if /i "%%a"=="epochs" set "CFG_EPOCHS=%%b"
                if /i "%%a"=="batch_size" set "CFG_BATCH_SIZE=%%b"
                if /i "%%a"=="lr_backbone" set "CFG_LR_BACKBONE=%%b"
                if /i "%%a"=="lr_new" set "CFG_LR_NEW=%%b"
                if /i "%%a"=="num_workers" set "CFG_NUM_WORKERS=%%b"
                if /i "%%a"=="val_frac" set "CFG_VAL_FRAC=%%b"
            )
        )
    )
    echo [OK] config.ini loaded
) else (
    echo [WARN] config.ini not found, using defaults
)

echo.
echo ==========================================================
echo   Forza VisionAI V2 - Model Training Launcher
echo ==========================================================
echo.

:: ---- environment checks (check_env.py) ----
python "!PACK_DIR!\check_env.py" --mode train
echo.

:: ---- data health check (60fps sampling + waypoint validity) ----
python "!PACK_DIR!\check_data.py" "!DATASET_DIR!"
echo.

:menu
echo Select training mode:
echo.
echo   [1] Warm-start train  (recommended, original weights)
echo   [2] Train from scratch (30 epochs)
echo   [3] Low VRAM train     (batch=16, no CLIP)
echo   [4] Diffusion head train (needs V2 model first)
echo   [5] Custom parameters
echo   [Q] Quit
echo.
set /p "choice=Enter choice [1-5/Q]: "
if "!choice: =!"=="" (
    echo [WARN] no input received, exiting.
    goto :quit
)
if /i "!choice: =!"=="1" goto :train_warmstart
if /i "!choice: =!"=="2" goto :train_scratch
if /i "!choice: =!"=="3" goto :train_lowvram
if /i "!choice: =!"=="4" goto :train_diffusion
if /i "!choice: =!"=="5" goto :train_custom
if /i "!choice: =!"=="Q" goto :quit
echo Invalid choice, try again.
echo.
goto :menu

:: ============================================================
:: Mode 1: warm-start from original weights
:: ============================================================
:train_warmstart
echo.
echo Starting warm-start training (original weights, !CFG_EPOCHS! epochs) ...
echo.
if not exist "!LEGACY_ABS!" (
    echo [ERROR] original weights not found: !CFG_LEGACY_WEIGHTS!
    echo         please place model_30.pt in: !DATA_DIR!\models\run\
    echo         or choose [2] train from scratch
    echo.
    pause
    goto :menu
)
echo [OK] original weights: !CFG_LEGACY_WEIGHTS!
echo.
cd /d "!SCRIPTS_DIR!"
python train_v2.py ^
    --dataset-dir !CFG_DATASET_DIR! ^
    --out-dir !CFG_MODELS_V2_DIR! ^
    --legacy-weights !CFG_LEGACY_WEIGHTS! ^
    --epochs !CFG_EPOCHS! ^
    --batch-size !CFG_BATCH_SIZE! ^
    --lr-backbone !CFG_LR_BACKBONE! ^
    --lr-new !CFG_LR_NEW! ^
    --num-workers !CFG_NUM_WORKERS! ^
    --val-frac !CFG_VAL_FRAC!
goto :after_train

:: ============================================================
:: Mode 2: train from scratch (30 epochs)
:: ============================================================
:train_scratch
echo.
echo Starting from-scratch training (30 epochs) ...
echo.
cd /d "!SCRIPTS_DIR!"
python train_v2.py ^
    --dataset-dir !CFG_DATASET_DIR! ^
    --out-dir !CFG_MODELS_V2_DIR! ^
    --epochs 30 ^
    --batch-size 32 ^
    --lr-backbone 1e-4 ^
    --lr-new 1e-3 ^
    --num-workers !CFG_NUM_WORKERS! ^
    --val-frac !CFG_VAL_FRAC!
goto :after_train

:: ============================================================
:: Mode 3: low VRAM (batch=16, no CLIP)
:: ============================================================
:train_lowvram
echo.
echo Starting low-VRAM training (batch=16, no CLIP) ...
echo.
cd /d "!SCRIPTS_DIR!"
python train_v2.py ^
    --dataset-dir !CFG_DATASET_DIR! ^
    --out-dir !CFG_MODELS_V2_DIR! ^
    --epochs 15 ^
    --batch-size 16 ^
    --no-clip ^
    --lr-backbone 1e-4 ^
    --lr-new 1e-3 ^
    --num-workers 2 ^
    --val-frac !CFG_VAL_FRAC!
goto :after_train

:: ============================================================
:: Mode 4: diffusion head training
:: ============================================================
:train_diffusion
echo.
echo Diffusion head training is not ready (train_diffusion.py missing).
echo.
pause
goto :menu

:: ============================================================
:: Mode 5: custom parameters
:: ============================================================
:train_custom
echo.
echo Custom parameter training:
echo.
set /p "custom_epochs=Epochs [default !CFG_EPOCHS!]: "
if "!custom_epochs!"=="" set "custom_epochs=!CFG_EPOCHS!"
set /p "custom_batch=Batch size [default !CFG_BATCH_SIZE!]: "
if "!custom_batch!"=="" set "custom_batch=!CFG_BATCH_SIZE!"
set /p "custom_lr_bb=Backbone LR [default 1e-4]: "
if "!custom_lr_bb!"=="" set "custom_lr_bb=1e-4"
set /p "custom_lr_new=New module LR [default !CFG_LR_NEW!]: "
if "!custom_lr_new!"=="" set "custom_lr_new=!CFG_LR_NEW!"
set /p "custom_noclip=Disable CLIP? [y/N]: "
set "noclip_flag="
if /i "!custom_noclip!"=="y" set "noclip_flag=--no-clip"
set /p "custom_legacy=Warm-start from original weights? [y/N]: "
set "legacy_flag="
if /i "!custom_legacy!"=="y" (
    if exist "!LEGACY_ABS!" (
        set "legacy_flag=--legacy-weights !CFG_LEGACY_WEIGHTS!"
    ) else (
        echo [WARN] original weights not found, training from scratch
    )
)
echo.
echo Confirm: epochs=!custom_epochs! batch=!custom_batch! lr_bb=!custom_lr_bb! lr_new=!custom_lr_new! noclip=!custom_noclip! legacy=!custom_legacy!
set /p "confirm=Start training? [Y/n]: "
if /i "!confirm!"=="n" goto :menu
echo.
cd /d "!SCRIPTS_DIR!"
python train_v2.py ^
    --dataset-dir !CFG_DATASET_DIR! ^
    --out-dir !CFG_MODELS_V2_DIR! ^
    --epochs !custom_epochs! ^
    --batch-size !custom_batch! ^
    --lr-backbone !custom_lr_bb! ^
    --lr-new !custom_lr_new! ^
    --num-workers !CFG_NUM_WORKERS! ^
    --val-frac !CFG_VAL_FRAC! ^
    !noclip_flag! !legacy_flag!
goto :after_train

:: ============================================================
:: after training
:: ============================================================
:after_train
echo.
echo ==========================================================
if !errorlevel! neq 0 (
    echo [ERROR] training exited with code !errorlevel!
) else (
    echo [OK] training finished.
    echo     checkpoints: !CFG_MODELS_V2_DIR!\model_v2_*.pt
    echo     next: run start.bat for inference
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
