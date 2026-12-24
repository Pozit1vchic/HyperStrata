@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "ROOT=%CD%"
set "CMAKE=%ROOT%\terminal\.venv\Scripts\cmake.exe"
set "NINJA=%ROOT%\terminal\.venv\Scripts\ninja.exe"
set "BUILD=%ROOT%\terminal\build-nemo-200"
if defined NEMO_BUILD_DIR set "BUILD=%NEMO_BUILD_DIR%"
set "OUT=%ROOT%\terminal\engine-poly\nemo-200"
set "VS=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if not exist "%VS%" (
    if not defined VCINSTALLDIR (
        echo ERROR: VS2022 BuildTools not found. Run from x64 Native Tools Command Prompt.
        exit /b 1
    )
) else (
    call "%VS%" || exit /b 1
)
if not defined CUDA_PATH set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9"
if not exist "%CUDA_PATH%\bin\nvcc.exe" (
    echo ERROR: NVIDIA toolkit nvcc.exe not found. Set CUDA_PATH to the installed CUDA 12.9 or newer toolkit.
    exit /b 1
)
if not exist "%CMAKE%" set "CMAKE=cmake.exe"
if not exist "%NINJA%" set "NINJA=ninja.exe"
set "PATH=%CUDA_PATH%\bin;%PATH%"
set "JOBS=%~1"
if not defined JOBS set "JOBS=6"
set "NINJA=%NINJA:\=/%"
set "NVCC=%CUDA_PATH:\=/%/bin/nvcc.exe"
"%CUDA_PATH%\bin\nvcc.exe" --version || exit /b 1
"%CMAKE%" -G Ninja "-DCMAKE_MAKE_PROGRAM=%NINJA%" -S "%ROOT%\engine" -B "%BUILD%" -DCMAKE_BUILD_TYPE=Release -DGGML_CCACHE=OFF -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF -DCMAKE_CUDA_ARCHITECTURES=120 "-DCMAKE_CUDA_COMPILER=%NVCC%" -DSTRATA_PORTABLE=OFF || exit /b 1
"%CMAKE%" --build "%BUILD%" --target strata-poly -j %JOBS% || exit /b 1
set "BIN=%BUILD%\strata-poly.exe"
if not exist "%BIN%" set "BIN=%BUILD%\bin\strata-poly.exe"
if not exist "%BIN%" (
    echo ERROR: build completed but strata-poly.exe not found at expected path.
    exit /b 1
)
if not exist "%OUT%" (
    mkdir "%OUT%" || exit /b 1
)
copy /Y "%BIN%" "%OUT%\strata-poly.exe" >nul || exit /b 1
echo Candidate: "%OUT%\strata-poly.exe"
echo Original binaries and active JSON config were not modified.
exit /b 0
