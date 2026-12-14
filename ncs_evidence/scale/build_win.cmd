@echo off
setlocal
cd /d "%~dp0"
if not exist compiled mkdir compiled
cd compiled
set "TMP=%CD%"
set "TEMP=%CD%"
if not defined VCToolsInstallDir call "%ProgramFiles%\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b 1
rem Standard MSVC OpenMP has no max reduction. Sum the final residuals serially.
findstr /V /C:"reduction(max:" ..\..\..\ncs_lbr\cpu_check.cpp > check_win.cpp
cl /nologo /EHsc /std:c++17 /O2 /openmp /LD check_win.cpp /link /EXPORT:biot_check /OUT:check.dll
if errorlevel 1 exit /b 1
nvcc -arch=sm_89 -O3 --shared -Xlinker /EXPORT:apply_h8 ..\..\..\ncs_lbr\h8.cu -o h8.dll
exit /b %ERRORLEVEL%
