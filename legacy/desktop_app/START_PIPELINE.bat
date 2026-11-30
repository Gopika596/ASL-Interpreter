@echo off
title ASL Vocabulary Pipeline - Full Auto
echo ============================================================
echo  MS-ASL FULL PIPELINE: download -^> extract -^> train loops
echo  until no downloadable clips remain. Safe to stop anytime
echo  (Ctrl+C) and rerun - it resumes where it left off.
echo.
echo  TIP: CLOSE Edge/Chrome before starting. yt-dlp borrows
echo  your logged-in YouTube cookies; locked browsers fail.
echo ============================================================
pause
cd /d "%~dp0"
.venv\Scripts\python.exe scripts\msasl_prepare.py all --workers 10 --max-per-word 12
echo.
echo Pipeline finished. Run:  py web_server.py   then refresh the site.
pause
