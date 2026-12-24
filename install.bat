@echo off
rem Creates a private Python environment in .venv and installs the required packages.
cd /d "%~dp0"
set PY=python
where py >nul 2>nul && set PY=py -3
%PY% --version || (echo Python 3.10 or newer is required: https://www.python.org & pause & exit /b 1)
if not exist .venv\Scripts\python.exe %PY% -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 (echo Installation failed.) else (echo Finished. Start the program with start.bat)
pause
