@echo off
setlocal
cd /d "%~dp0"
if not exist build mkdir build
cd build
set "TMP=%CD%"
set "TEMP=%CD%"
if not defined VCToolsInstallDir call "%ProgramFiles%\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b 1
nvcc -arch=sm_89 -O3 --shared -std=c++17 ..\biot.cu -o biot.dll
exit /b %ERRORLEVEL%
