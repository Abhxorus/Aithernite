@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo AVISO: sin Docker el codigo del modelo se ejecuta sin aislamiento (solo con revision estatica previa).
echo Experimento rapido con 3 semillas: unos 55 minutos (4 condiciones: C0, C1, C5, C6).
python -m drhen_agent run --config laptop_4060_seguro --preset rapido --semillas 1,2,3 --sin-docker
echo.
pause
