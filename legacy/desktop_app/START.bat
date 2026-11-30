@echo off
title ASL Translator Server
cd /d "%~dp0"

rem Always replace any OLD copy so you always run the newest build
powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'web_server\.py' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }" >nul 2>&1

echo ============================================
echo  ASL TRANSLATOR SERVER
echo.
echo  THIS WINDOW IS THE SERVER.
echo   - Keep it OPEN while using the app
echo     (minimizing is fine).
echo   - Your browser opens http://127.0.0.1:5000
echo     automatically.
echo   - If the server ever stops, it RESTARTS
echo     itself in 3 seconds and reopens the page.
echo   - To stop everything: close this window.
echo ============================================
echo.

:runloop
".venv\Scripts\python.exe" web_server.py
echo.
echo Server stopped - restarting in 3 s and reopening the page...
start "" http://127.0.0.1:5000
timeout /t 3 >nul
goto runloop
