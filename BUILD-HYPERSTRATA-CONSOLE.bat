@echo off
setlocal
rem Optional developer action; runtime assets are already bundled.
call "%~dp0terminal\serve\console-src\BUILD-CONSOLE.cmd"
exit /b %errorlevel%
