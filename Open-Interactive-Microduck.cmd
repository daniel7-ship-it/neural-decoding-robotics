@echo off
cd /d "%~dp0"
set "PYTHONPATH=%CD%\src"
".venv\Scripts\python.exe" -m neuralduck.interactive_demo %*
if errorlevel 1 pause
