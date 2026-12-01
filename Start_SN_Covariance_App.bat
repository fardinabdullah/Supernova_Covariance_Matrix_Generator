@echo off
REM ------------------------------------------------------------------
REM  Double-click to start the Supernova Covariance Toolkit web app.
REM  Your browser opens at http://localhost:8501 automatically.
REM  Keep this window open while you use the app; close it to stop.
REM ------------------------------------------------------------------
cd /d "%~dp0"
title SN Covariance Toolkit
if not exist ".venv\Scripts\streamlit.exe" (
    echo The project environment was not found in "%~dp0.venv".
    echo Run:  python -m venv .venv   then   .venv\Scripts\python.exe -m pip install -e ".[all]"
    pause
    exit /b 1
)
echo Starting the SN Covariance Toolkit ...  (close this window to stop it)
".venv\Scripts\streamlit.exe" run "src\sncov\app.py" --server.port 8501 --browser.gatherUsageStats false
pause
