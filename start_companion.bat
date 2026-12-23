@echo off
setlocal EnableExtensions
chcp 65001 >nul
cd /d "%~dp0"

set "VENV_DIR=%~dp0.venv"
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"
set "VENV_PYW=%VENV_DIR%\Scripts\pythonw.exe"
set "SITE_PKG=%VENV_DIR%\Lib\site-packages"

if exist "%VENV_PYW%" (
    if exist "%VENV_PY%" (
        "%VENV_PY%" -V >nul 2>&1
        if not errorlevel 1 (
            goto :check_deps
        )
    )
    echo [Roxy] Найдено повреждённое или перенесённое окружение .venv. Пересоздаю...
    rmdir /s /q "%VENV_DIR%"
)

:setup_venv
call :find_python
if not defined PY_EXE (
    echo.
    echo [Roxy] Не найден Python 3.10+ на этом компьютере.
    where winget >nul 2>&1
    if not errorlevel 1 (
        echo Хотите установить Python 3.12 автоматически через winget?
        choice /c YN /n /m "Нажмите Y (да) или N (нет): "
        if not errorlevel 2 (
            echo [Roxy] Устанавливаю Python 3.12...
            winget install -e --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements
            call :find_python
        )
    )
)

if not defined PY_EXE (
    echo.
    echo Установите Python 3.10 или новее с сайта:
    echo   https://www.python.org/downloads/
    echo Важно: при установке поставьте галочку "Add python.exe to PATH".
    echo После установки запустите этот файл снова.
    echo.
    pause
    exit /b 1
)

echo [Roxy] Первый запуск: создаю виртуальное окружение .venv...
"%PY_EXE%" %PY_ARG% -m venv "%VENV_DIR%"
if errorlevel 1 (
    echo [Roxy] Ошибка при создании .venv.
    pause
    exit /b 1
)

:check_deps
if exist "%SITE_PKG%\PySide6" (
    if exist "%SITE_PKG%\PIL" (
        if exist "%SITE_PKG%\numpy" (
            if exist "%SITE_PKG%\cv2" (
                goto :launch
            )
        )
    )
)

:install_deps
echo [Roxy] Устанавливаю зависимости из requirements.txt (может занять пару минут)...
"%VENV_PY%" -m pip install -r "%~dp0requirements.txt"
if errorlevel 1 (
    echo.
    echo [Roxy] Не удалось установить зависимости. Проверьте подключение к интернету.
    pause
    exit /b 1
)

:launch
start "" "%VENV_PYW%" -m src.main %*
exit /b 0

:find_python
set "PY_EXE="
set "PY_ARG="
call :try_python "py" "-3"
if defined PY_EXE goto :eof
call :try_python "python" ""
if defined PY_EXE goto :eof
call :try_python "python3" ""
if defined PY_EXE goto :eof
if exist "%LocalAppData%\Python\bin\python.exe" (
    call :try_python "%LocalAppData%\Python\bin\python.exe" ""
    if defined PY_EXE goto :eof
)
for /d %%D in ("%LocalAppData%\Python\pythoncore-*") do (
    if exist "%%~fD\python.exe" (
        call :try_python "%%~fD\python.exe" ""
        if defined PY_EXE goto :eof
    )
)
for /d %%D in ("%LocalAppData%\Programs\Python\Python3*") do (
    if exist "%%~fD\python.exe" (
        call :try_python "%%~fD\python.exe" ""
        if defined PY_EXE goto :eof
    )
)
for /d %%D in ("%ProgramFiles%\Python3*") do (
    if exist "%%~fD\python.exe" (
        call :try_python "%%~fD\python.exe" ""
        if defined PY_EXE goto :eof
    )
)
goto :eof

:try_python
"%~1" %~2 -c "import sys, venv; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
if not errorlevel 1 (
    set "PY_EXE=%~1"
    set "PY_ARG=%~2"
)
goto :eof
