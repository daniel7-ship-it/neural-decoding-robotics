@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=src"
set /p COVARIANCE_EXPERIMENT=<artifacts\covariance-current.txt
".venv\Scripts\python.exe" -m neuralduck.covariance_report "%COVARIANCE_EXPERIMENT%"
if errorlevel 1 exit /b 1
if /I "%~1"=="--no-open" exit /b 0
start "" "%COVARIANCE_EXPERIMENT%\report.html"
