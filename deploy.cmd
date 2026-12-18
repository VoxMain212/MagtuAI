@echo off
if defined MAGTUAI_PYTHON goto custom
if exist "%~dp0.venv\Scripts\python.exe" goto local
where py >nul 2>nul
if errorlevel 1 goto path_python
py -3 -c "import sys; sys.exit(sys.version_info < (3, 12))" >nul 2>nul
if errorlevel 1 goto path_python
py -3 "%~dp0scripts\deploy.py" %*
exit /b %errorlevel%

:local
"%~dp0.venv\Scripts\python.exe" "%~dp0scripts\deploy.py" %*
exit /b %errorlevel%

:path_python
where python >nul 2>nul
if errorlevel 1 goto missing
python -c "import sys; sys.exit(sys.version_info < (3, 12))" >nul 2>nul
if errorlevel 1 goto missing
python "%~dp0scripts\deploy.py" %*
exit /b %errorlevel%

:custom
if not exist "%MAGTUAI_PYTHON%" (
  echo MAGTUAI_PYTHON must point to an existing Python executable. 1>&2
  exit /b 1
)
"%MAGTUAI_PYTHON%" "%~dp0scripts\deploy.py" %*
exit /b %errorlevel%

:missing
echo Python 3.12 or newer is required. Add it to PATH or set MAGTUAI_PYTHON to python.exe. 1>&2
exit /b 1
