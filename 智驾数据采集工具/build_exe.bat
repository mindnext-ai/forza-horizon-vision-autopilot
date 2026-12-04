@echo off
REM ============================================================
REM  MindNext Driving Data Collector - build a standalone .exe
REM
REM  Produces dist\MindNextCollector\MindNextCollector.exe with
REM  MindNext recorded in the file's version information
REM  (CompanyName / ProductName / LegalCopyright).
REM
REM  ASCII-only on purpose: Chinese text inside batch blocks is
REM  unreliable under chcp 65001, so Chinese comes from Python.
REM
REM  Usage:
REM    build_exe.bat                onedir build (recommended)
REM    build_exe.bat --onefile      single-file build
REM    build_exe.bat --clean        wipe build\ and dist\ first
REM    build_exe.bat --sign cert.pfx   build then code-sign
REM ============================================================

setlocal EnableExtensions
chcp 65001 >nul 2>&1
title MindNext Collector - Build

set "TOOL_DIR=%~dp0"
if "%TOOL_DIR:~-1%"=="\" set "TOOL_DIR=%TOOL_DIR:~0,-1%"
cd /d "%TOOL_DIR%"

set "TOOL_TMP=%TOOL_DIR%\.tmp"
if not exist "%TOOL_TMP%" mkdir "%TOOL_TMP%" >nul 2>&1
if exist "%TOOL_TMP%" set "TEMP=%TOOL_TMP%"
if exist "%TOOL_TMP%" set "TMP=%TOOL_TMP%"

set "BUILD_TOOLS=%TOOL_DIR%\build_tools"
set "VENDOR=%TOOL_DIR%\vendor"
set "REQ=%TOOL_DIR%\requirements.txt"
set "MIRROR=https://pypi.tuna.tsinghua.edu.cn/simple"
set "PIP_FLAGS=--disable-pip-version-check --no-input --timeout 20 --retries 3"

call :find_python
if not defined SYS_PY goto no_python

REM Runtime dependencies must be present so PyInstaller can bundle them.
call :deps_ok
if errorlevel 1 (
    echo Installing runtime dependencies into vendor ...
    "%SYS_PY%" -m pip install --target "%VENDOR%" -r "%REQ%" %PIP_FLAGS%
    if errorlevel 1 "%SYS_PY%" -m pip install --target "%VENDOR%" -r "%REQ%" -i %MIRROR% %PIP_FLAGS%
    call :deps_ok
    if errorlevel 1 goto deps_failed
)

REM PyInstaller lives in its own folder so the shipped vendor\ stays clean.
"%SYS_PY%" -c "import sys;sys.path.insert(0,r'%BUILD_TOOLS%');import PyInstaller" >nul 2>&1
if not errorlevel 1 goto build

echo Installing PyInstaller into build_tools ...
"%SYS_PY%" -m pip install --target "%BUILD_TOOLS%" pyinstaller %PIP_FLAGS%
if errorlevel 1 "%SYS_PY%" -m pip install --target "%BUILD_TOOLS%" pyinstaller -i %MIRROR% %PIP_FLAGS%
"%SYS_PY%" -c "import sys;sys.path.insert(0,r'%BUILD_TOOLS%');import PyInstaller" >nul 2>&1
if errorlevel 1 goto pyi_failed

:build
set "PYTHONPATH=%BUILD_TOOLS%;%VENDOR%"
"%SYS_PY%" "%TOOL_DIR%\build_exe.py" %*
set "EXITCODE=%ERRORLEVEL%"
if not "%EXITCODE%"=="0" (
    echo.
    echo Build failed with code %EXITCODE%.
    pause
)
exit /b %EXITCODE%

REM ---------------------------------------------------------- helpers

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
echo   Install it from https://www.python.org/downloads/windows/
echo   and tick "Add python.exe to PATH", then run this again.
echo ============================================================
echo.
pause
exit /b 1

:deps_failed
echo.
echo ============================================================
echo   Failed to install runtime dependencies into:
echo     %VENDOR%
echo   Try manually:
echo     "%SYS_PY%" -m pip install --target "%VENDOR%" -r "%REQ%"
echo ============================================================
echo.
pause
exit /b 1

:pyi_failed
echo.
echo ============================================================
echo   Failed to install PyInstaller into:
echo     %BUILD_TOOLS%
echo   Try manually:
echo     "%SYS_PY%" -m pip install --target "%BUILD_TOOLS%" pyinstaller
echo ============================================================
echo.
pause
exit /b 1
