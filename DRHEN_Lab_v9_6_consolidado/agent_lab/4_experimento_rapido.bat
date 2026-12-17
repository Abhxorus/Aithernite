@echo off
chcp 65001 >nul
cd /d "%~dp0"
python -m drhen_agent run --config laptop_4060_seguro --preset rapido
echo.
pause
