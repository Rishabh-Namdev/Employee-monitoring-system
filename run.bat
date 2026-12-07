@echo off
REM One-command launcher for Windows.
REM   run.bat [video]           analysis + dashboard (default video: VIDEO_SOURCE in config\config.py)
REM   run.bat analyze [video]   analysis only
REM   run.bat dashboard         dashboard only (uses existing logs)
REM   run.bat zones <video>     draw machine zones on a video frame
setlocal
cd /d "%~dp0"

if not exist .venv (
  echo ^>^> Creating virtual environment in .venv
  python -m venv .venv || goto :error
)
call .venv\Scripts\activate.bat
if not exist .venv\.installed (
  echo ^>^> Installing requirements and models ^(first run only^)
  python -m pip install --upgrade pip
  pip install -r requirements.txt || goto :error
  python setup.py
  type nul > .venv\.installed
)

if "%~1"=="" ( python scripts\run_complete_system.py & goto :eof )
if /i "%~1"=="analyze" goto :analyze
if /i "%~1"=="dashboard" ( python scripts\run_complete_system.py --dashboard-only & goto :eof )
if /i "%~1"=="zones" goto :zones
python scripts\run_complete_system.py --video "%~1"
goto :eof

:analyze
if "%~2"=="" ( python scripts\run_activity_monitoring.py ) else ( python scripts\run_activity_monitoring.py --video "%~2" )
goto :eof

:zones
if "%~2"=="" ( echo Usage: run.bat zones ^<video^> & goto :eof )
python src\utils\zone_mapper.py "%~2" config\machine_zones.json
goto :eof

:error
echo Something went wrong. See the messages above.
exit /b 1
