@echo off
chcp 65001 >nul
title Turkiye Hassas Hava Durumu Sunucusu
cd /d "%~dp0"
echo ==========================================================
echo   Turkiye 81 Il ve 973 Ilce Hava Durumu Sunucusu (PWA)
echo   Adres: http://localhost:8000
echo ==========================================================
".\.venv\Scripts\python.exe" -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
pause
