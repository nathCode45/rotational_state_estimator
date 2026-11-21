@echo off
rem Opens the explorer in JupyterLab. Extra arguments go to JupyterLab.
setlocal
if not exist "%~dp0..\.venv\Scripts\python.exe" (
    echo The Python environment is missing. Run lab\setup.cmd first.
    exit /b 1
)
set JUPYTER_RUNTIME_DIR=%~dp0..\.venv\jupyter-runtime
cd /d "%~dp0"
"%~dp0..\.venv\Scripts\python.exe" -m jupyterlab explorer.ipynb %*
