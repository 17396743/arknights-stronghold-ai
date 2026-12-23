@echo off
setlocal
cd /d "%~dp0"
set "PY_EXE=python"
if exist ".venv\Scripts\python.exe" set "PY_EXE=.venv\Scripts\python.exe"
if exist "stronghold_maa\.venv\Scripts\python.exe" set "PY_EXE=stronghold_maa\.venv\Scripts\python.exe"
"%PY_EXE%" -B -X utf8 stronghold_maa\web_ui.py %*
if errorlevel 1 pause
