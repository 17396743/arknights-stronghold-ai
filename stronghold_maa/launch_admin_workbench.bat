@echo off
setlocal
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "launch_admin_workbench.ps1" %*
if %errorlevel% neq 0 pause
