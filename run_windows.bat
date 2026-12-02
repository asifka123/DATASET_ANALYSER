@echo off
REM Creates a virtual environment on first run, installs dependencies and starts the app.
cd /d "%~dp0"
if not exist .venv (
    py -3.11 -m venv .venv || python -m venv .venv
    call .venv\Scripts\activate.bat
    python -m pip install --upgrade pip
    pip install -r requirements.txt
) else (
    call .venv\Scripts\activate.bat
)
python main.py %*
