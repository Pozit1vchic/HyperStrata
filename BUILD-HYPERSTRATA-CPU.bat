@echo off
chcp 65001 >nul
setlocal EnableExtensions
cd /d "%~dp0"
set "ROOT=%CD%"
set "BUILD=%ROOT%\build-hyperstrata-cpu"
set "OUT=%ROOT%\terminal\engine-hyper"
set "CMAKE=cmake.exe"
if exist "%ROOT%\terminal\.venv\Scripts\cmake.exe" set "CMAKE=%ROOT%\terminal\.venv\Scripts\cmake.exe"
if defined HYPER_CMAKE set "CMAKE=%HYPER_CMAKE%"
"%CMAKE%" -S "%ROOT%\engine" -B "%BUILD%" -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_NATIVE_EXPERTS=OFF -DSTRATA_BUILD_TESTS=OFF || exit /b 1
"%CMAKE%" --build "%BUILD%" --config Release --target hyperstrata-inspect hyperstrata-quantize -j 4 || exit /b 1
if not exist "%OUT%" mkdir "%OUT%"
for %%T in (hyperstrata-inspect hyperstrata-quantize) do (
    if exist "%BUILD%\Release\%%T.exe" (
        copy /Y "%BUILD%\Release\%%T.exe" "%OUT%\%%T.exe" >nul || exit /b 1
    ) else (
        copy /Y "%BUILD%\%%T.exe" "%OUT%\%%T.exe" >nul || exit /b 1
    )
)
echo Built host-only inspector and quant cache tools. No CUDA inference binary was built by this script.
exit /b 0
