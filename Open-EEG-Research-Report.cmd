@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Missing local Python environment. See README.md.
  exit /b 1
)
set "PYTHONPATH=src"
".venv\Scripts\python.exe" -m neuralduck.completion_report
if errorlevel 1 exit /b 1
if /I "%~1"=="--no-open" exit /b 0
start "" "artifacts\consolidated-report\report.html"
