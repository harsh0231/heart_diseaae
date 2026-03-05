@echo off
title Heart Disease Predictor
color 0B
echo ============================================
echo   Heart Disease Prediction App
echo ============================================
echo.

:: Navigate to project directory
cd /d D:\heatdisease

:: ── Step 1: Kill any process running on port 8501 ──
echo [1/3] Checking for existing process on port 8501...
for /f "tokens=5" %%a in ('netstat -aon ^| findstr ":8501" ^| findstr "LISTENING" 2^>nul') do (
    echo       Found process PID: %%a - Killing it...
    taskkill /PID %%a /F >nul 2>&1
)
echo       Port 8501 is free.
echo.

:: ── Step 2: Check and install required libraries ──
echo [2/3] Checking required libraries...

set LIBS=streamlit numpy pandas scikit-learn joblib xgboost seaborn matplotlib
set MISSING=

for %%L in (%LIBS%) do (
    pip show %%L >nul 2>&1
    if errorlevel 1 (
        echo       [MISSING] %%L
        set MISSING=!MISSING! %%L
    ) else (
        echo       [OK]      %%L
    )
)

:: Enable delayed expansion for MISSING variable
setlocal enabledelayedexpansion
if not "!MISSING!"=="" (
    echo.
    echo       Installing missing libraries:!MISSING!
    pip install !MISSING! --quiet
    if errorlevel 1 (
        echo.
        echo [ERROR] Failed to install some libraries. Please check your Python/pip setup.
        pause
        exit /b 1
    )
    echo       All missing libraries installed successfully.
) else (
    echo       All libraries are already installed.
)
endlocal
echo.

:: ── Step 3: Run the Streamlit app ──
echo [3/3] Launching Streamlit app...
echo.
echo ============================================
echo   App running at: http://localhost:8501
echo   Press Ctrl+C to stop the server
echo ============================================
echo.
streamlit run app.py --server.port 8501
pause
