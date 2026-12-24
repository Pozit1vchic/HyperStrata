@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "ENTRY=%~dp0tools\windows\build_native.py"
if defined HYPERSTRATA_PYTHON goto :override
if exist "%~dp0terminal\.venv\Scripts\python.exe" goto :venv
if exist "%~dp0terminal\python\python.exe" goto :bundled
where py.exe >nul 2>nul
if errorlevel 1 goto :system
py -3 "%ENTRY%" %*
exit /b %errorlevel%
:override
if not exist "%HYPERSTRATA_PYTHON%" (
    echo ERROR: HYPERSTRATA_PYTHON does not name an existing python.exe. 1>&2
    exit /b 2
)
"%HYPERSTRATA_PYTHON%" "%ENTRY%" %*
exit /b %errorlevel%
:venv
"%~dp0terminal\.venv\Scripts\python.exe" "%ENTRY%" %*
exit /b %errorlevel%
:bundled
"%~dp0terminal\python\python.exe" "%ENTRY%" %*
exit /b %errorlevel%
:system
where python.exe >nul 2>nul
if errorlevel 1 (
    echo ERROR: Python not found. Set HYPERSTRATA_PYTHON to the existing native Python interpreter. 1>&2
    exit /b 2
)
python.exe "%ENTRY%" %*
exit /b %errorlevel%
