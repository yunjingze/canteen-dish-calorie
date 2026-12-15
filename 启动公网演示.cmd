@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

echo.
echo   Canteen dish demo - public tunnel launcher
echo   Folder: %CD%
echo.
echo   Starts the local server if needed, then a Cloudflare quick tunnel.
echo   The public URL is printed in this window.
echo   The URL changes each time the tunnel restarts.
echo   Keep this window open; press Ctrl+C to stop.
echo.

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\start_public.ps1" -Port 8000 -Open
if errorlevel 1 (
  echo.
  echo   The public tunnel did not start. Check the message above.
  echo   Try again in a minute, or double-click the local launcher instead.
  pause
)
