@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || exit /b 2
if not exist "terminal\python\python.exe" goto :missing
if not exist "HOST-FILES.sha256" goto :missing
if not exist "ENTRYPOINTS.sha256" goto :missing
call BUILD-HYPERSTRATA.bat 6 --scope runtime
if errorlevel 1 exit /b 1
"terminal\python\python.exe" "tools\windows\package_portable.py" %*
exit /b %errorlevel%
:missing
echo Extract the complete Windows developer kit with its offline host and entrypoints before packaging. 1>&2
exit /b 2
