@echo off
cd /d "%~dp0..\..\"
.venv\Scripts\python.exe standalone_scripts\valve_views_generator\main.py
pause
