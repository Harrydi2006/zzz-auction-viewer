@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if not exist "assets.sha256" goto error
if not exist ".venv\Scripts\python.exe" (
  where py >nul 2>&1
  if errorlevel 1 (
    python -m venv .venv || goto error
  ) else (
    py -3.12 -m venv .venv || goto error
  )
)
".venv\Scripts\python.exe" -I -c "import sys,struct,tkinter; assert sys.version_info[:2]==(3,12) and struct.calcsize('P')==8" || goto error
".venv\Scripts\python.exe" -I -m pip install --only-binary=:all: -r requirements.txt || goto error
".venv\Scripts\python.exe" -I -m pip check || goto error
".venv\Scripts\python.exe" -I -B -X utf8 setup_assets.py || goto error
".venv\Scripts\python.exe" -I -B -X utf8 check.py || goto error
echo Ready. Run Launch.cmd after reviewing README.md and RIGHTS.md.
if /i not "%~1"=="--test" pause
exit /b 0
:error
echo Installation failed. Check Python 3.12 x64, dependencies and authorized resources.
if /i not "%~1"=="--test" pause
exit /b 1
