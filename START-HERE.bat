@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
if not "%~1"=="" (
  call "%~dp0hyperstrata.cmd" %*
  exit /b %errorlevel%
)
title HyperStrata
set /p HYPER_VERSION=<"%~dp0HYPERSTRATA_VERSION"
echo HyperStrata %HYPER_VERSION%
echo Existing models and upstream installations will not be modified.
echo.
echo 1. BUILD-HYPERSTRATA.bat     - compile native CUDA engine
echo 2. hyperstrata.cmd doctor   - local diagnostics
echo 3. hyperstrata.cmd --help   - serve, run, inspect, autotune, benchmark, quantize
echo 4. README-HYPERSTRATA-RU.md - instructions and actual support limits
echo.
call "%~dp0hyperstrata.cmd" doctor
exit /b %errorlevel%
