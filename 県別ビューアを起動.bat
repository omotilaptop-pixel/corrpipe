@echo off
cd /d "%~dp0"
.venv\Scripts\python.exe -m corrpipe gui config.yaml
pause
