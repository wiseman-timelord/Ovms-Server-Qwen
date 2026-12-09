@echo off
REM OVMS-Server-Qwen.bat
REM Batch menu for OVMS Qwen Model Server.
REM No parentheses in logic per project constraint.

REM ==== Static Configuration ====
set "TITLE=OVMS-Server-Qwen"
title %TITLE%
mode con cols=84 lines=30
powershell -noprofile -command "& { $w = $Host.UI.RawUI; $b = $w.BufferSize; $b.Height = 6000; $w.BufferSize = $b; }"

:: DP0 TO SCRIPT BLOCK
set "ScriptDirectory=%~dp0"
set "ScriptDirectory=%ScriptDirectory:~0,-1%"
cd /d "%ScriptDirectory%"
echo Dp0'd to Script Directory.

REM ==== Admin Check ====
net session >nul 2>&1
if %errorLevel% NEQ 0 (
    echo Error: Admin Required!
    timeout /t 2 >nul
    echo Right Click, Run As Administrator.
    timeout /t 2 >nul
    pause
    exit /b 1
)
echo Status: Administrator
timeout /t 1 >nul

REM Ensure base directories exist
if not exist "data"    mkdir data
if not exist "scripts" mkdir scripts
if not exist "venv"    mkdir venv

REM Locate system Python - prioritized detection for 3.12+
set "SYSPYTHON="

python3.14 --version >nul 2>&1
if not errorlevel 1 set "SYSPYTHON=python3.14"
if not "%SYSPYTHON%"=="" goto :found_python

python3.13 --version >nul 2>&1
if not errorlevel 1 set "SYSPYTHON=python3.13"
if not "%SYSPYTHON%"=="" goto :found_python

python3.12 --version >nul 2>&1
if not errorlevel 1 set "SYSPYTHON=python3.12"
if not "%SYSPYTHON%"=="" goto :found_python

py -3.12 --version >nul 2>&1
if not errorlevel 1 set "SYSPYTHON=py -3.12"
if not "%SYSPYTHON%"=="" goto :found_python

python --version >nul 2>&1
if not errorlevel 1 set "SYSPYTHON=python"
if not "%SYSPYTHON%"=="" goto :found_python

echo.
echo   ERROR: Python 3.12+ not found on PATH.
echo   Install Python from https://python.org then re-run.
echo.
pause
exit /b 1

:found_python

set "VENVPY=venv\Scripts\python.exe"

:menu
REM cls
echo ================================================================================
echo       OVMS-Server-Qwen: Batch Menu
echo ================================================================================
echo.
echo.
echo.
echo.
echo.
echo.
echo.
echo.
echo.
echo.
echo       1. Run Main Program
echo.
echo       2. Run Installation
echo.
echo.
echo.
echo.
echo.
echo.
echo.
echo.
echo.
echo.
echo ================================================================================
set "CHOICE="
set /p "CHOICE=Selection; Menu Options = 1-2, Exit Batch = X: "

if /i "%CHOICE%"=="1" goto :run_program
if /i "%CHOICE%"=="2" goto :run_install
if /i "%CHOICE%"=="x" goto :exit_batch

goto :menu

:run_program
if not exist "%VENVPY%" goto :no_venv
timeout /t 1 >nul

cls
echo ================================================================================
echo       OVMS-Server-Qwen: Starting Program...
echo ================================================================================
echo.
"%VENVPY%" launcher.py
echo.
echo   Application exited.
timeout /t 2 >nul
goto :menu

:no_venv
echo.
echo   Virtual environment not found at .\venv\
echo   Please run option 2 Installation first.
echo.
pause
goto :menu

:run_install
echo.
echo   Starting installer...
echo.
%SYSPYTHON% installer.py

echo.
echo   Installer exited.
timeout /t 2 >nul
goto :menu

:exit_batch
echo.
echo   Goodbye.
echo.
exit /b 0