@echo off
setlocal
cd /d "%~dp0"
set "catalog=artifacts\shortstamer-corpus-v1-2026-11-24"
if not exist "%catalog%\manifest.json" set "catalog=artifacts\cmu-linked-films-v1"
if defined SHORTSTAMER_CORPUS set "catalog=%SHORTSTAMER_CORPUS%"
if not defined SHORTSTAMER_PYTHON if exist ".venv\Scripts\python.exe" set "SHORTSTAMER_PYTHON=.venv\Scripts\python.exe"
if defined SHORTSTAMER_PYTHON goto run
where py >nul 2>nul
if not errorlevel 1 goto python_launcher
if not defined SHORTSTAMER_PYTHON set "SHORTSTAMER_PYTHON=python"
:run
"%SHORTSTAMER_PYTHON%" -X utf8 -m src.server --corpus "%catalog%" %*
exit /b %errorlevel%
:python_launcher
py -3 -X utf8 -m src.server --corpus "%catalog%" %*
exit /b %errorlevel%
