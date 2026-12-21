@echo off
REM Run the app from its own folder, whatever the caller's working directory is.
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Virtualenv not found. Create it first:
    echo     python -m venv .venv
    echo     .venv\Scripts\python.exe -m pip install -r requirements.txt
    pause
    exit /b 1
)

".venv\Scripts\python.exe" -m app.main %*
if errorlevel 1 pause
