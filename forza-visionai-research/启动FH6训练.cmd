@echo off
rem MindNext FH6 training launcher (ASCII-only content; %~dp0 handles unicode path at runtime)
chcp 65001 >nul
cd /d %~dp0
"C:\Users\lenovo\AppData\Local\Programs\Python\Python312\python.exe" train_fh6.py --dataset-dir ..\data\dataset_fh6 --out-dir ..\data\models\run_fh6 --hours 1.5 --port 8780
pause
