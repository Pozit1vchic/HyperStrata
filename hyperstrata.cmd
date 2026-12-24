@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
if defined HYPERSTRATA_PYTHON goto :override
if exist "%~dp0terminal\python\python.exe" goto :bundled
if exist "%~dp0terminal\.venv\Scripts\python.exe" goto :venv
where py.exe >nul 2>nul
if errorlevel 1 goto :system
py -3 "%~dp0hyperstrata.py" %*
exit /b %errorlevel%
:override
if not exist "%HYPERSTRATA_PYTHON%" (
    echo ERROR: HYPERSTRATA_PYTHON must be the full path of an existing python.exe. 1>&2
    exit /b 2
)
"%HYPERSTRATA_PYTHON%" "%~dp0hyperstrata.py" %*
exit /b %errorlevel%
:venv
"%~dp0terminal\.venv\Scripts\python.exe" "%~dp0hyperstrata.py" %*
exit /b %errorlevel%
:bundled
"%~dp0terminal\python\python.exe" "%~dp0hyperstrata.py" %*
exit /b %errorlevel%
:system
where python.exe >nul 2>nul
if errorlevel 1 (
    echo ERROR: Python not found. Set HYPERSTRATA_PYTHON to the existing compatible Python interpreter. 1>&2
    exit /b 2
)
python.exe "%~dp0hyperstrata.py" %*
exit /b %errorlevel%
