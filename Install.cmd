@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if not exist "assets.sha256" goto error
echo [1/3] Checking Python and preparing a private environment...
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -File "%~dp0runtime.ps1" || goto error
echo [2/3] Installing dependencies...
".venv\Scripts\python.exe" -I -m pip install --disable-pip-version-check --only-binary=:all: -r requirements.txt || goto error
".venv\Scripts\python.exe" -I -m pip check || goto error
echo [3/3] Verifying models and testing the viewer...
".venv\Scripts\python.exe" -I -B -X utf8 setup_assets.py || goto error
".venv\Scripts\python.exe" -I -B -X utf8 check.py || goto error
".venv\Scripts\python.exe" -I -B app\viewer_version.py >".venv\viewer.ready" || goto error
echo Ready. Run Launch.cmd after reviewing README.md and RIGHTS.md.
if /i not "%~1"=="--test" pause
exit /b 0
:error
echo Installation failed. Check the messages above. See README.md for offline and manual setup.
if /i not "%~1"=="--test" pause
exit /b 1
