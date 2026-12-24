@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "PY=%CD%\terminal\.venv\Scripts\python.exe"
set "CAND=%CD%\terminal\engine-poly\nemo-200\strata-poly.exe"
set "CFG=%CD%\terminal\strata-nemochonk-heretic.json"
set "REPORT=%~1"
if not defined REPORT set "REPORT=%CD%\nemo200-ab.json"
if not exist "%PY%" (
  echo ERROR: Existing PolyStrata Python environment not found.
  exit /b 1
)
if not exist "%CAND%" (
  echo ERROR: Build the candidate with BUILD-NEMO-200.bat first.
  exit /b 1
)
if not exist "%CFG%" (
  echo ERROR: Expected actual NemoChonk run JSON is missing. See NEMO200-RU.md.
  exit /b 1
)
echo Close any currently running PolyStrata server before the sequential A/B.
echo This runs new experimental flags together; do isolated A/B if any fails.
"%PY%" "%CD%\tools\bench\nemo_decode_ab.py" pair --config "%CFG%" --candidate-exe "%CAND%" --candidate-env STRATA_NEMO_CPU_TILES=128x16 --candidate-env STRATA_POLY_MXFP4_GROUPS=1 --candidate-env STRATA_NEMO_CUDA_DECODE_V2=1 --candidate-env STRATA_NEMO_CUDA_GDP_STAGE3=1 --candidate-env STRATA_NEMO_CUDA_HC3_REGS=1 --candidate-env STRATA_POLY_FAST_CACHE_HOST=1 --candidate-env STRATA_POLY_PIN_WORKERS=auto --candidate-env STRATA_NEMO_PREFILL_D2H_V2=1 --candidate-env STRATA_NEMO_PREFILL_ROUTER_AHEAD=1 --tokens 256 --repeats 3 --output "%REPORT%"
exit /b %ERRORLEVEL%
