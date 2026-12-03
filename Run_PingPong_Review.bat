@echo off
cd /d "%~dp0"
python pingpong_review_gui.py %*
if errorlevel 1 pause
