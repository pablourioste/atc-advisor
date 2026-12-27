@echo off
cd /d "%~dp0"
"%USERPROFILE%\.venvs\atc\Scripts\python.exe" -W ignore examples\screen.py
pause
