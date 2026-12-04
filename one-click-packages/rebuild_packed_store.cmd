@echo off
chcp 65001 >nul 2>&1
cd /d "%~dp0..\forza-visionai-research"
set "PYTHONIOENCODING=utf-8"
"D:\anaconda\envs\forza-visionai\python.exe" rebuild_packed_store.py > "..\data\models\run_v4_full\rebuild.log" 2>&1
exit /b %errorlevel%
