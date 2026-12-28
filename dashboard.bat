@echo off
cd /d "%~dp0"
set PY=C:\Users\Divya Rajaram\AppData\Local\Programs\Python\Python314\python.exe
if not exist "%PY%" set PY=python
"%PY%" -m src.dashboard --serve
