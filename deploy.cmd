@echo off
where py >nul 2>nul
if errorlevel 1 goto python
py -3 "%~dp0scripts\deploy.py" %*
exit /b %errorlevel%
:python
where python >nul 2>nul
if errorlevel 1 (
  echo Python 3.12 or newer is required. 1>&2
  exit /b 1
)
python "%~dp0scripts\deploy.py" %*
exit /b %errorlevel%
