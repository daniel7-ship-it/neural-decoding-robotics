@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=src"
".venv\Scripts\python.exe" -m neuralduck.human_rest_report
if errorlevel 1 exit /b 1
echo Saved report regenerated. No desktop browser was opened.
set /p REST_EXPERIMENT=<artifacts\human-rest-current.txt
echo Report: %CD%\%REST_EXPERIMENT%\report.html
