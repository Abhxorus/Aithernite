@echo off
chcp 65001 >nul
cd /d "%~dp0"
python -m drhen_agent doctor --config laptop_4060_seguro
echo.
pause
