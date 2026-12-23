@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

REM 检查管理员权限（抓包模块需要管理员权限抓网卡流量）
net session >nul 2>&1
if %errorlevel% neq 0 (
    echo [StrongholdMAA] 正在请求管理员权限以支持网络抓包...
    powershell -NoProfile -ExecutionPolicy Bypass -Command "Start-Process -FilePath '%~f0' -Verb RunAs"
    exit /b
)

set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
title StrongholdMAA Web Console

set "PY_EXE=%~dp0.venv\Scripts\python.exe"
if not exist "%PY_EXE%" (
    echo [错误] 找不到虚拟环境 Python: %PY_EXE%
    pause
    exit /b 1
)

echo ================================================================
echo   StrongholdMAA Web 图形控制台
echo   启动后会自动在浏览器打开 http://127.0.0.1:8765/
echo   关闭本黑色窗口即可停止控制台。
echo ================================================================
"%PY_EXE%" -X utf8 stronghold_maa\web_ui.py %*
pause
