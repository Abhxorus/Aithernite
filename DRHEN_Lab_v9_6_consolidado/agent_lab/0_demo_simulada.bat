@echo off
chcp 65001 >nul
cd /d "%~dp0"
python -m drhen_agent run --config simulado --preset rapido --simulado
echo.
pause
