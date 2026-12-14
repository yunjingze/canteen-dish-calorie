@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "PORT=8000"
set "URL=http://127.0.0.1:%PORT%"

echo.
echo   Canteen dish demo - one-click launcher
echo   Folder: %CD%
echo.

rem Already running? Open the page and exit.
curl.exe -s "%URL%/api/health" 2>nul | findstr /C:"\"ok\":true" >nul
if not errorlevel 1 (
  echo   The demo server is already running. Opening the browser page...
  start "" "%URL%"
  ping -n 3 127.0.0.1 >nul
  exit /b 0
)

rem Port taken by something else? Fail fast instead of waiting.
powershell -NoProfile -Command "if (Get-NetTCPConnection -LocalPort %PORT% -State Listen -ErrorAction SilentlyContinue) { exit 0 } else { exit 1 }" >nul 2>nul
if not errorlevel 1 (
  echo   Port %PORT% is already used by another program.
  echo   Close it, then run this file again.
  pause
  exit /b 1
)

echo   Starting the server in a new window...
echo   Keep that window open during the demo. Cold start takes about one minute.
start "FoodDemo Server (keep this window open)" powershell -NoProfile -ExecutionPolicy Bypass -NoExit -File "%~dp0scripts\start_demo.ps1" -Port %PORT%

set /a TRIES=0
:wait_loop
set /a TRIES+=1
curl.exe -s "%URL%/api/health" 2>nul | findstr /C:"\"ok\":true" >nul
if not errorlevel 1 goto ready
if %TRIES% GEQ 150 goto failed
ping -n 2 127.0.0.1 >nul
goto wait_loop

:failed
echo.
echo   The server did not become ready within 150 seconds.
echo   Check the error message in the server window.
pause
exit /b 1

:ready
echo   Server is ready. Opening the demo page in your browser...
start "" "%URL%"
echo   Done. You can close this launcher window.
ping -n 4 127.0.0.1 >nul
exit /b 0
