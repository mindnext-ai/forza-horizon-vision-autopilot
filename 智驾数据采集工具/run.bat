@echo off
REM ============================================================
REM  MindNext Driving Data Collector - portable launcher
REM
REM  This file is intentionally ASCII-only: Chinese text inside
REM  batch blocks is unreliable under chcp 65001 (a lesson from
REM  the main project), so every Chinese message comes from
REM  Python instead.
REM
REM  Dependencies are installed into a local "vendor" folder with
REM  the system Python's own pip. We deliberately do NOT create a
REM  venv: some Windows setups make pip inside a venv spin forever
REM  (observed: pip in .venv burned CPU with a thread explosion and
REM  never returned, while the identical command with the system
REM  Python finished in seconds).
REM
REM  Usage:
REM    run.bat                 start the graphical interface
REM    run.bat --web           phone/tablet remote control (no GUI)
REM    run.bat --doctor        run the environment self-check
REM    run.bat --simulate      verify the pipeline without the game
REM    run.bat --record        headless recording
REM ============================================================

setlocal EnableExtensions
chcp 65001 >nul 2>&1
title MindNext Collector

set "TOOL_DIR=%~dp0"
if "%TOOL_DIR:~-1%"=="\" set "TOOL_DIR=%TOOL_DIR:~0,-1%"
cd /d "%TOOL_DIR%"

REM Use a temp folder inside the tool directory. Installing packages needs a
REM writable temporary directory, and on machines where TEMP points at a
REM cleaned-up or locked location pip fails with "No usable temporary
REM directory found" (or spins for minutes trying candidates).
set "TOOL_TMP=%TOOL_DIR%\.tmp"
if not exist "%TOOL_TMP%" mkdir "%TOOL_TMP%" >nul 2>&1
if exist "%TOOL_TMP%" set "TEMP=%TOOL_TMP%"
if exist "%TOOL_TMP%" set "TMP=%TOOL_TMP%"

set "VENDOR=%TOOL_DIR%\vendor"
set "REQ=%TOOL_DIR%\requirements.txt"
set "MIRROR=https://pypi.tuna.tsinghua.edu.cn/simple"

REM Every pip call gets a timeout and --no-input: a blocked or slow network
REM must fail visibly instead of hanging forever with no output.
set "PIP_FLAGS=--disable-pip-version-check --no-input --timeout 20 --retries 3"

REM Reuse the dependency folder via PYTHONPATH, and also let main.py add it
REM to sys.path so "python main.py" works on its own.
set "PYTHONPATH=%VENDOR%"

call :find_python
if not defined SYS_PY goto no_python

call :deps_ok
if not errorlevel 1 goto launch

echo ============================================================
echo   MindNext Driving Data Collector
echo   First run on this computer.
echo   Downloading dependencies into the local "vendor" folder.
echo   Internet access is required; this takes 1-3 minutes.
echo ============================================================
echo.
echo Base Python : %SYS_PY%
echo Target      : %VENDOR%
echo.

if not exist "%VENDOR%" mkdir "%VENDOR%" >nul 2>&1

echo Installing dependencies ...
"%SYS_PY%" -m pip install --target "%VENDOR%" -r "%REQ%" %PIP_FLAGS%
if errorlevel 1 goto deps_retry
call :deps_ok
if errorlevel 1 goto deps_failed
echo.
echo Dependencies ready.
echo.
goto launch

:deps_retry
echo.
echo Default package index failed. Retrying with a mirror ...
"%SYS_PY%" -m pip install --target "%VENDOR%" -r "%REQ%" -i %MIRROR% %PIP_FLAGS%
if errorlevel 1 goto deps_failed
call :deps_ok
if errorlevel 1 goto deps_failed

:launch
"%SYS_PY%" "%TOOL_DIR%\main.py" %*
set "EXITCODE=%ERRORLEVEL%"
if not "%EXITCODE%"=="0" (
    echo.
    echo Program exited with code %EXITCODE%.
    pause
)
exit /b %EXITCODE%

REM ---------------------------------------------------------- helpers

REM Exit code 0 when every runtime dependency can be imported from vendor.
:deps_ok
"%SYS_PY%" -c "import sys;sys.path.insert(0,r'%VENDOR%');import numpy,cv2,windows_capture" >nul 2>&1
exit /b %ERRORLEVEL%

:find_python
set "SYS_PY="
call :try_python python
if defined SYS_PY exit /b 0
call :try_python python3
if defined SYS_PY exit /b 0
for /f "delims=" %%I in ('py -3 -c "import sys;print(sys.executable)" 2^>nul') do set "SYS_PY=%%I"
exit /b 0

:try_python
if defined SYS_PY exit /b 0
for /f "delims=" %%I in ('where %1 2^>nul') do call :accept_python "%%I"
exit /b 0

:accept_python
if defined SYS_PY exit /b 0
REM Reject the Microsoft Store python.exe alias: it is 0 bytes and its
REM version check either opens the Store or fails.
for %%A in ("%~1") do if %%~zA LSS 1000 exit /b 0
%~1 -c "import sys;raise SystemExit(0 if sys.version_info>=(3,9) else 1)" >nul 2>&1
if errorlevel 1 exit /b 0
set "SYS_PY=%~1"
exit /b 0

REM ---------------------------------------------------------- errors

:no_python
echo.
echo ============================================================
echo   Python 3.9 or newer was not found on this computer.
echo.
echo   1. Download it from:
echo        https://www.python.org/downloads/windows/
echo   2. During installation, tick
echo        "Add python.exe to PATH"
echo   3. Then run run.bat again.
echo.
echo   Note: the Microsoft Store alias for python.exe does not
echo   count - install the real Python from python.org.
echo ============================================================
echo.
pause
exit /b 1

:deps_failed
echo.
echo ============================================================
echo   Failed to install dependencies.
echo.
echo   Try running this command manually:
echo     "%SYS_PY%" -m pip install --target "%VENDOR%" -r "%REQ%"
echo.
echo   If you are behind a firewall, use the mirror:
echo     "%SYS_PY%" -m pip install --target "%VENDOR%" -r "%REQ%" -i %MIRROR%
echo.
echo   If it complains about a temporary directory, create a folder
echo   named .tmp next to run.bat and try again.
echo ============================================================
echo.
pause
exit /b 1
