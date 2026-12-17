@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo AVISO: sin Docker el codigo del modelo se ejecuta sin aislamiento (solo con revision estatica previa).
python -m drhen_agent run --config laptop_4060_seguro --preset rapido --sin-docker
echo.
pause
