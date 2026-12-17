# DRHEN Lab — última copia consolidada (1 dic 2026)

Esta copia contiene el árbol completo de laboratorio recuperado desde DRHEN v9.1 y actualizado en orden con el overlay v9.2 y los parches v9.3, v9.4 y v9.5. La rama de desarrollo más reciente incluida es **SSM v9.5 multiescala experimental**.

## Qué hay aquí

- `include/drhen/ssm/`: bloque SSM selectivo, inferencia incremental, checkpointing, scan SSD experimental, paralelismo por lote e inicializaciones temporales.
- `apps/`: benchmarks de SSM, generación incremental, kernels de entrenamiento y pruebas anteriores del laboratorio.
- `tests/`: pruebas de SSM, step y suites anteriores.
- `docs/`: documentación histórica y `DRHEN_LABORATORY_COMPLETE_REPORT_2026-12-01.md`.
- `reports/`: resultados históricos generados dentro del proyecto.
- `lab_evidence/`: copias de informes, CSV y validación actual organizadas por rama experimental.
- `patches_applied/`: parches usados para reconstruir esta snapshot y manifiesto de orden.

## Compilar y probar el SSM

Requisitos usados en la validación adjunta: CMake, compilador C++20. La validación actual se realizó con GCC 14.2 en Linux; Visual Studio/MSVC no ha sido certificado en esta sesión.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DDRHEN_BUILD_VISUALIZER=OFF
cmake --build build --target drhen_ssm_bench_v2 ssm_tests ssm_step_tests -j2
ctest --test-dir build -R '^(ssm_tests|ssm_step_tests)$' --output-on-failure
```

Última comprobación registrada: `ssm_tests` 17/17; `ssm_step_tests` 8/8, `step() == forward()` con diferencia máxima 0.0.

## Inicializaciones SSM experimentales

- Base: comportamiento predeterminado.
- Multiescala con atenuación de `dr`: `--ssm-temporal-scales`.
- Multiescala sin atenuación de `dr`: `--ssm-temporal-scales-no-dr-attenuation`.

La inicialización multiescala sigue siendo experimental, no es el default. El informe consolidado resume las limitaciones y los protocolos. La prueba multietapa de cinco tareas está diseñada, pero aún no ejecutada.
