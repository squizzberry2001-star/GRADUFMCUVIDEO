@echo off
title FamilyMart Comic Video Generator - Web Studio
cd /d "%~dp0"
echo ============================================================
echo   FAMILYMART COMIC BOOK VIDEO GENERATOR (WEB STUDIO)
echo   Menjalankan server lokal di http://127.0.0.1:8765 ...
echo   Biarkan jendela ini tetap terbuka selama membuat video.
echo ============================================================
start "" cmd /c "timeout /t 3 /nobreak >nul && start http://127.0.0.1:8765"
uv run python app.py
pause
