@echo off
setlocal
call "%~dp0engine\tests\nemo_cuda_qualify.cmd" %*
exit /b %ERRORLEVEL%
