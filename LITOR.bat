@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PY="
set "PYARGS="
if exist "%~dp0python\python.exe" set "PY=%~dp0python\python.exe"
if not defined PY if exist "%~dp0.venv\Scripts\python.exe" set "PY=%~dp0.venv\Scripts\python.exe"
if not defined PY (
    where python >nul 2>nul && set "PY=python"
)
if not defined PY (
    where py >nul 2>nul && (
        set "PY=py"
        set "PYARGS=-3"
    )
)
if not defined PY (
    echo [LITOR] No se encontro Python 3 en esta PC.
    echo Instala Python 3.11+ ^(https://www.python.org/downloads/^) y vuelve a ejecutar LITOR.bat.
    pause
    exit /b 1
)
"%PY%" %PYARGS% -c "import jinja2, numpy, PIL, psutil, regex, requests" >nul 2>nul
if errorlevel 1 (
    if exist "%~dp0requirements.txt" (
        echo [LITOR] Instalando dependencias de Python...
        if not exist "%~dp0python\python.exe" if not exist "%~dp0.venv\Scripts\python.exe" (
            "%PY%" %PYARGS% -m venv "%~dp0.venv" >nul 2>nul
            if exist "%~dp0.venv\Scripts\python.exe" (
                set "PY=%~dp0.venv\Scripts\python.exe"
                set "PYARGS="
            )
        )
        "%PY%" %PYARGS% -m pip install --disable-pip-version-check -q -r "%~dp0requirements.txt"
        if errorlevel 1 (
            echo [LITOR] Error instalando dependencias. Ejecuta: pip install -r requirements.txt
            pause
            exit /b 1
        )
    )
)
"%PY%" %PYARGS% -u "%~dp0app\litor.py" %*
set "CODE=%errorlevel%"
if not "%CODE%"=="0" pause
exit /b %CODE%
