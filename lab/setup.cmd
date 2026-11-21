@echo off
rem Creates the Python environment. Run once.
setlocal
cd /d "%~dp0.."

if exist ".venv\Scripts\python.exe" goto have_venv
python3 -m venv .venv 2>nul || python -m venv .venv
if errorlevel 1 (
    echo Could not create a virtual environment. Install Python 3.10 or newer and try again.
    exit /b 1
)
:have_venv

".venv\Scripts\python.exe" -m pip install --quiet --upgrade pip
".venv\Scripts\python.exe" -m pip install --quiet -e lab
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" -m ipykernel install --sys-prefix --name python3 --display-name "Python 3 (ipykernel)" >nul
echo Done. Start the explorer with lab\start.cmd
