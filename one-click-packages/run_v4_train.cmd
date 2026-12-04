@echo off
chcp 65001 >nul 2>&1
setlocal
cd /d "%~dp0..\forza-visionai-research"
set "PYTHONIOENCODING=utf-8"
set "PY=D:\anaconda\envs\forza-visionai\python.exe"

echo [V4] Training on full dataset (16+17+18) -> data/models/run_v4_full
"%PY%" train_v4.py --dataset-dir ../data/dataset --out-dir ../data/models/run_v4_full --epochs 15 --batch-size 32 --num-workers 4 --no-pin-memory --amp --legacy-weights ../data/models/run/model_30.pt
if errorlevel 1 goto :fail

copy /Y ..\data\models\run_v4_full\model_v4_15.pt ..\data\models\run_v4\model_v4_15.pt >nul
copy /Y ..\data\models\run_v4_full\meta.json ..\data\models\run_v4\meta.json >nul
echo [V4] TRAIN DONE, promoted model_v4_15.pt + meta.json to run_v4
exit /b 0

:fail
echo [V4] TRAIN FAILED, see data/models/run_v4_full/train.log
exit /b 1
