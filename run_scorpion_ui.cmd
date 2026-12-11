@echo off
cd /d "%~dp0"
set PYTHONPATH=src
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
python -m scorpion --ui
pause
