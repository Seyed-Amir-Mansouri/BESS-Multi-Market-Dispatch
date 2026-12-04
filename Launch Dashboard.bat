@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "BESS_PYTHON=%CD%\.venv\Scripts\python.exe"

if exist "%BESS_PYTHON%" goto check_environment
echo Creating the dashboard environment...
py -3 -c "import sys; raise SystemExit(sys.version_info < (3, 11))" >nul 2>&1
if not errorlevel 1 (
    py -3 -m venv "%CD%\.venv"
    if errorlevel 1 goto setup_failed
    goto check_environment
)
python -c "import sys; raise SystemExit(sys.version_info < (3, 11))" >nul 2>&1
if errorlevel 1 (
    echo Python 3.11 or newer was not found. Install Python from python.org and enable Add Python to PATH.
    goto failed
)
python -m venv "%CD%\.venv"
if errorlevel 1 goto setup_failed

:check_environment
"%BESS_PYTHON%" -c "import sys; raise SystemExit(sys.version_info < (3, 11))"
if errorlevel 1 (
    echo The existing .venv could not start with Python 3.11 or newer. Rename .venv and run this batch file again.
    goto failed
)
"%BESS_PYTHON%" -c "import hashlib, pathlib; s=pathlib.Path('.venv/bess-dashboard-dependencies.txt'); raise SystemExit(not s.is_file() or s.read_text().strip() != hashlib.sha256(pathlib.Path('pyproject.toml').read_bytes()).hexdigest())" >nul 2>&1
if errorlevel 1 goto install
"%BESS_PYTHON%" -m pip check >nul 2>&1
if errorlevel 1 goto install
goto start_dashboard

:install
echo Installing the dashboard packages. The first setup needs internet access.
setlocal
set "TEMP=%CD%\.venv\dashboard-temp"
set "TMP=%TEMP%"
if not exist "%TEMP%\" (
    mkdir "%TEMP%"
    if errorlevel 1 goto setup_failed
)
"%BESS_PYTHON%" -m pip install -e ".[analysis,afrr]"
if errorlevel 1 goto setup_failed
endlocal
"%BESS_PYTHON%" -m pip check
if errorlevel 1 goto setup_failed
"%BESS_PYTHON%" -c "import hashlib, pathlib; pathlib.Path('.venv/bess-dashboard-dependencies.txt').write_text(hashlib.sha256(pathlib.Path('pyproject.toml').read_bytes()).hexdigest())"
if errorlevel 1 goto setup_failed

:start_dashboard
if /i "%~1"=="--check" exit /b 0
echo Starting the dashboard. Keep this window open while you use it.
"%BESS_PYTHON%" -m bess_optimizer.pilot dashboard --open-browser
if errorlevel 1 goto failed
exit /b 0

:setup_failed
echo Setup failed. Check the message above, your internet connection, and write permissions for this folder.

:failed
if /i "%~1"=="--check" exit /b 1
pause
exit /b 1
