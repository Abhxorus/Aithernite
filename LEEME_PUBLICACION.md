# Aithernite — paquete de publicación (corte 14-dic-2026)

1. `Aithernite_1_documento.zip` — informe técnico (`AITHERNITE_informe_cientifico.md`), `MANIFEST_SHA256.txt`, licencias y avisos, este archivo.
2. `Aithernite_2_laboratorio.zip` — laboratorio DRHEN consolidado (compila y pasa 15/15 pruebas + `learning_tests`). Léase `INVENTARIO_ARQUITECTURAS.md` dentro.
3. `Aithernite_3_experimentos_y_datos.zip` — `ssm/`, `hyena/`, `3dsc/` (informes, diseños, datos por semilla, registros) y `modelos/` (PackNet30 semillas 101–103; Z0 de las semillas 101 y 102).
4. `Aithernite_4_gaming.zip` — Gaming v0.2 (código, sin ejecutar de extremo a extremo) y la evidencia de v0.1 (sesión de 30 episodios).

Verificación: `sha256sum -c MANIFEST_SHA256.txt` desde la carpeta donde estén los cuatro zips.
Cada informe de `3dsc/entrega_*` lleva su propio código fuente (`src/`), datos (`datos/`) y órdenes de ejecución.
