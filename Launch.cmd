@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "AUCTION_PEER=0"
set "AUCTION_PERF_LOG=0"
set "AUCTION_SAVE_IMAGES=0"
if not exist ".venv\Scripts\pythonw.exe" goto error
".venv\Scripts\python.exe" -I -B check.py --assets || goto error
start "" "%~dp0.venv\Scripts\pythonw.exe" -B -E -s -X utf8 "%~dp0app\desktop.py"
exit /b 0
:error
echo Run Install.cmd with a complete authorized resource pack first.
pause
exit /b 1
