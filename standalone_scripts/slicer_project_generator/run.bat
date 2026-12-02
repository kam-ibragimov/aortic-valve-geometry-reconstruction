@echo off
cd /d "%~dp0..\..\"
.venv\Scripts\python.exe standalone_scripts\slicer_project_generator\main.py
pause
