@echo off
setlocal
cd /d "%~dp0"
if not defined SHORTSTAMER_PYTHON if exist ".venv\Scripts\python.exe" set "SHORTSTAMER_PYTHON=.venv\Scripts\python.exe"
if not defined SHORTSTAMER_PYTHON (
  where py >nul 2>nul
  if not errorlevel 1 goto python_launcher
  set "SHORTSTAMER_PYTHON=python"
)
if defined SHORTSTAMER_CORPUS (
  "%SHORTSTAMER_PYTHON%" -X utf8 -m src.server --corpus "%SHORTSTAMER_CORPUS%" %*
) else (
  "%SHORTSTAMER_PYTHON%" -X utf8 run.py %*
)
exit /b %errorlevel%
:python_launcher
py -3.12 -c "import sys" >nul 2>nul
if errorlevel 1 (set "minor=3.11") else (set "minor=3.12")
if defined SHORTSTAMER_CORPUS (
  py -%minor% -X utf8 -m src.server --corpus "%SHORTSTAMER_CORPUS%" %*
) else (
  py -%minor% -X utf8 run.py %*
)
exit /b %errorlevel%
