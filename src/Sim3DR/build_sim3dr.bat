@echo off
rem Build the Sim3DR Cython extension in place.
rem Every path is relative to this folder or discovered from the system, so the
rem MaGA project stays self-contained when it is moved to another machine.
setlocal
set "SIM3DR_HOME=%~dp0"

rem --- locate the MSVC build environment (fall back to a fixed install) ---------
set "VS_HOME="
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if exist "%VSWHERE%" (
  for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do (
    set "VS_HOME=%%i"
  )
)
if defined VS_HOME (
  call "%VS_HOME%\VC\Auxiliary\Build\vcvars64.bat" >nul
) else (
  call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
)

rem --- Cython lives in .\pylib (needed only to rebuild) ------------------------
set "PYTHONPATH=%SIM3DR_HOME%pylib"
cd /d "%SIM3DR_HOME%Sim3DR"
python setup.py build_ext --inplace
