@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=src"
".venv\Scripts\python.exe" -m neuralduck.eeg_backtracking_report
if errorlevel 1 exit /b 1
echo Saved backtracking report regenerated. No desktop browser was opened.
