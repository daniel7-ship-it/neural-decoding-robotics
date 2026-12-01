@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=src"
".venv\Scripts\python.exe" -m neuralduck.eeg_bandit_report
if errorlevel 1 exit /b 1
echo Saved reward-learning report regenerated. No desktop browser was opened.
