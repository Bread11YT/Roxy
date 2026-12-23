@echo off
setlocal EnableExtensions
chcp 65001 >nul
cd /d "%~dp0"

set "VENV_PY=%~dp0.venv\Scripts\python.exe"
if not exist "%VENV_PY%" (
    echo [Roxy] Сначала создайте .venv, запустив start_companion.bat
    pause
    exit /b 1
)

"%VENV_PY%" -m PyInstaller --version >nul 2>&1
if errorlevel 1 (
    echo [Roxy] Устанавливаю PyInstaller в .venv...
    "%VENV_PY%" -m pip install pyinstaller
    if errorlevel 1 (
        echo [Roxy] Не удалось установить PyInstaller.
        pause
        exit /b 1
    )
)

echo [Roxy] Собираю автономный Roxy.exe...
"%VENV_PY%" -m PyInstaller --noconfirm --clean "%~dp0Roxy.spec"
if errorlevel 1 (
    echo [Roxy] Ошибка сборки.
    pause
    exit /b 1
)

echo.
echo [Roxy] Готово! Файл создан: %~dp0dist\Roxy.exe
exit /b 0
