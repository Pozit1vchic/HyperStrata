@echo off
setlocal
cd /d "%~dp0"
rem Explicit developer rebuild only; installed HyperStrata runs the shipped dist without npm.
call npm ci --no-audit --no-fund
if errorlevel 1 exit /b 1
call npm run check
if errorlevel 1 exit /b 1
call npm run build
exit /b %errorlevel%
