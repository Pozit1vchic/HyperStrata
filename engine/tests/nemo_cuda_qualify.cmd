@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "MODE="
if /I "%~1"=="--bench" set "MODE=--bench"
if not "%~1"=="" if not defined MODE goto usage
if not "%~2"=="" goto usage

where cl.exe >nul 2>nul
if errorlevel 1 if exist "%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" call "%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
where cl.exe >nul 2>nul
if errorlevel 1 (
  echo Open an x64 Native Tools Command Prompt for Visual Studio and retry.
  exit /b 2
)
set "NVCC="
if defined CUDA_PATH if exist "%CUDA_PATH%\bin\nvcc.exe" set "NVCC=%CUDA_PATH%\bin\nvcc.exe"
if not defined NVCC for /f "delims=" %%I in ('where nvcc.exe 2^>nul') do if not defined NVCC set "NVCC=%%I"
if not defined NVCC (
  echo CUDA toolkit not found. Set CUDA_PATH to the installed CUDA 12.9 folder.
  exit /b 2
)
if not defined TEMP (
  echo Missing TEMP environment variable.
  exit /b 2
)
set "OUT=%TEMP%\nemo_cuda_checks_%RANDOM%_%RANDOM%"
if exist "%OUT%" (
  echo Output folder already exists, please retry.
  exit /b 2
)
mkdir "%OUT%" || exit /b 2
pushd "%~dp0..\.." || exit /b 2
echo Using: "%NVCC%"
echo Test executables in: "%OUT%"
for %%T in (nemo_decode_v2_parity nemo_gdp_stage3_test nemo_hc3_regs_test) do (
  echo Building %%T for SM120...
  "%NVCC%" -std=c++17 -O3 -arch=sm_120 -Iengine/include "engine/tests/%%T.cu" -o "%OUT%\%%T.exe"
  if errorlevel 1 goto failed
  "%OUT%\%%T.exe" %MODE%
  if errorlevel 1 goto failed
)
popd
echo All CUDA kernel checks passed. Model throughput is a separate benchmark.
exit /b 0

:failed
echo A CUDA build or parity check failed. Do not enable the experimental paths.
popd
exit /b 1

:usage
echo Usage: "%~nx0" [--bench]
exit /b 2
