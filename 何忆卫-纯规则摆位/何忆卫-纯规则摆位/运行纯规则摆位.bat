@echo off
setlocal
chcp 65001 >nul
pushd "%~dp0" || exit /b 1
set "RULE_PY=python"
if exist "stronghold_maa\.venv\Scripts\python.exe" set "RULE_PY=stronghold_maa\.venv\Scripts\python.exe"
if exist ".venv\Scripts\python.exe" set "RULE_PY=.venv\Scripts\python.exe"
"%RULE_PY%" -X utf8 -c "import numpy" >nul 2>&1
if errorlevel 1 (
    echo 运行需要 Python 3.10 或更高版本，以及 NumPy。
    echo 请检查 Python 环境，安装依赖可执行 "%RULE_PY%" -m pip install numpy
    set "RULE_RC=1"
    goto finish
)
"%RULE_PY%" -X utf8 "stronghold_rl_ai\solo_rules.py" %*
set "RULE_RC=%ERRORLEVEL%"
:finish
popd
if "%~1"=="" pause
exit /b %RULE_RC%
