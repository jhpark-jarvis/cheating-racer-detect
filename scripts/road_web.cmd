@echo off
setlocal
cd /d "%~dp0.."
set "PYTHON=python"
if exist ".tools\road-cpu\Scripts\python.exe" set "PYTHON=.tools\road-cpu\Scripts\python.exe"
echo Local research review. Press Ctrl+C to stop.
"%PYTHON%" -B -m scripts.road_web --research --open --port 8765
if errorlevel 1 pause
