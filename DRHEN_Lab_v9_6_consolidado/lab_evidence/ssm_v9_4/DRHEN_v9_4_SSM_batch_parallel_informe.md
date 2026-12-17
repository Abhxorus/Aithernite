# DRHEN v9.4 — reutilización de buffers y paralelismo por lote en SSM

## Objetivo

Reducir el tiempo de pared por actualización de entrenamiento del SSM sin cambiar su función, sus parámetros entrenables ni su algoritmo de optimización. Esta versión no intenta reducir todavía el número de actualizaciones necesarias para aprender una tarea; mejora la ejecución de cada actualización.

Base: árbol v9.3 (checkpointing y prototipo SSD). La ruta SSD escalar queda sin cambios y desactivada por defecto.

## Cambios

### 1. Reutilización de buffers

- `SelectiveSSM` conserva buffers temporales de forward y backward como miembros reutilizables.
- `SSMLM` conserva buffers de normalización, mezcla y gradientes.
- `layer_in_`, `norm_s_` y `caches_` ya no se reinician con `assign(L,{})` en cada forward; se usa `resize()` para conservar capacidad y cachés existentes.
- Se mantiene la misma operación matemática. Esta optimización reduce asignaciones potenciales; no se atribuye una mejora de tiempo independiente sin benchmark A/B dedicado.

### 2. Paralelismo opcional entre secuencias del batch

Se añade `LMConfig::batch_threads`, cuyo valor predeterminado es `1`.

Cuando es mayor que uno:
- El forward distribuye las secuencias independientes del lote entre workers.
- Cada worker posee una copia privada del bloque SSM por capa, sus buffers de trabajo y sus gradientes.
- Cada worker escribe solamente las filas de lote asignadas.
- El backward procesa las mismas particiones en paralelo y suma los gradientes privados en el vector plano del modelo al terminar cada capa.
- Los parámetros se sincronizan desde el vector plano autoritativo antes de cada forward.
- El número efectivo de workers nunca supera el tamaño del batch.

La opción es configurable desde `drhen_ssm_bench_v2` mediante `--batch-threads N` (alias `--threads N`). También se incorpora al benchmark de kernels. Nuevo ejecutable `drhen_ssm_parallel_train_bench`:

```text
drhen_ssm_parallel_train_bench [batch] [tokens] [repeats] [max_threads] [checkpoint_stride]
```

El valor predeterminado sigue siendo un hilo. Así, los resultados previos y la memoria de ejecución serial no cambian si no se activa la opción.

## Validación funcional

Compilado con GCC 14.2, C++20, Release `-O2` en Linux.

Targets construidos:
- `ssm_tests`
- `ssm_step_tests`
- `drhen_ssm_bench_v2`
- `drhen_ssm_train_kernel_bench`
- `drhen_ssm_parallel_train_bench`

CTest de SSM: 2/2 targets correctos. El binario `ssm_tests` reporta 12/12 pruebas correctas, incluidas:
- gradientes por diferencias finitas en doble precisión;
- causalidad y determinismo;
- equivalencia de gradientes entre ejecución serial y paralela;
- equivalencia de checkpointing y SSD experimental con la recurrencia de referencia.

`ssm_step_tests`: 6/6 configuraciones con `step() == forward()`, diferencia máxima observada `0.000e+00`.

La prueba serial/paralela usa doble precisión, lote de 5 secuencias, longitud 13 y máscara no trivial. Compara pérdida y logits con tolerancia `1e-12`, y gradientes con `1e-9`.

También se completó un smoke test del ejecutable de evaluación con `--batch-threads 3`. Ese smoke test solo valida la ruta de integración y no se interpreta como evaluación de aprendizaje.

**Alcance de validación:** no se ha compilado todavía con MSVC/Visual Studio ni se ha probado en CUDA/GPU. Las mediciones de rendimiento son de CPU.

## Benchmarks

Configuración de modelo:
- batch = 16;
- SSM de 3 capas, `d_model=64`, 4 cabezas, `head_dim=8`, estado 16;
- checkpoint stride = 16;
- tipo `float`;
- AdamW con LR `3e-3`;
- ejecución fijada a CPUs lógicas 0–2 del entorno disponible;
- mediana de 21, 31 o 41 iteraciones medidas por proceso, con tres iteraciones iniciales de calentamiento descartadas.

Se midió por separado forward, backward y AdamW. El total es la suma de esas tres fases. Se repitieron los procesos para observar variación del entorno.

### Medianas de las ejecuciones repetidas

| Longitud | Hilos | Mediana de total por actualización | Speedup vs 1 hilo |
|---:|---:|---:|---:|
| 64 | 1 | 39.904 ms | 1.00x |
| 64 | 2 | 25.983 ms | 1.54x |
| 64 | 3 | 26.555 ms | 1.50x |
| 144 | 1 | 99.823 ms | 1.00x |
| 144 | 2 | 53.047 ms | 1.88x |
| 144 | 3 | 66.128 ms | 1.51x |

Estos valores son medianas entre procesos repetidos de la columna `total_ms`; los valores completos por proceso y fase están en `DRHEN_v9_4_SSM_parallel_bench.csv`.

La mediana de AdamW dentro de las ejecuciones individuales fue aproximadamente 0.2 ms, despreciable frente a forward y backward. El resultado más consistente en este entorno fue que dos workers redujeron el tiempo total; tres workers no mejoraron de manera consistente sobre dos.

Los tiempos variaron entre procesos, especialmente en el caso de longitud 144. El entorno expone solo tres CPUs lógicas y comparte recursos de virtualización; por ello estas cifras son indicativas, no una promesa de speedup en otra máquina. Se debe repetir el benchmark en el equipo de destino antes de fijar `batch_threads` para producción.

## Limitaciones y costes

1. **No reduce los pasos de aprendizaje.** El cambio reduce el coste de pared por actualización. Todavía no mejora la eficiencia muestral ni demuestra que el modelo necesite menos ejemplos/actualizaciones para converger.
2. **Uso adicional de memoria al paralelizar.** Cada worker replica bloques SSM, gradientes y buffers temporales. `training_cache_bytes()` mide las activaciones/cache del forward, no el total de memoria RSS ni todas las copias de los workers. La configuración serial (`batch_threads=1`) sigue siendo la opción de menor memoria auxiliar.
3. **Paralelismo por secuencias.** No acelera una sola secuencia ni los lotes muy pequeños; el beneficio depende del batch, longitud, CPU y coste de lanzar/juntar hilos.
4. **Creación de hilos por capa y fase.** La implementación crea y une threads por cada forward/backward de capa. Un pool persistente podría reducir ese overhead en una versión posterior.
5. **No hay kernel SSD/GPU optimizado.** El prototipo SSD escalar anterior se mantiene separado. El paralelismo añadido no equivale a la implementación CUDA/SSD de Mamba-2.
6. **Benchmark secuencial anterior corregido.** Durante la auditoría se detectó que la ruta de referencia de `drhen_ssm_train_kernel_bench` ejecutaba `backward()` dos veces dentro de cada repetición cronometrada. Se corrigió para que cada repetición mida exactamente un forward y un backward. No deben compararse directamente los tiempos históricos afectados por ese error con los de esta versión.

## Recomendación de uso

- Mantener `batch_threads=1` por defecto.
- En el entorno de prueba, dos workers dieron el mejor equilibrio en los lotes medidos.
- Probar primero `--batch-threads 2` en el hardware de destino y medir tanto tiempo por actualización como memoria total del proceso.
- Conservar `checkpoint_stride=16` si se prioriza ahorrar memoria de activaciones.
- Mantener `ssd_chunk_size=0` hasta disponer de una ruta por bloques realmente optimizada.

Ejemplo:

```bash
cmake --build build --target drhen_ssm_bench_v2 drhen_ssm_parallel_train_bench
./build/drhen_ssm_bench_v2 --seeds 5 --steps 6000 --delays 48,128 --archs s --batch-threads 2 --checkpoint-stride 16 --out reports/ssm_parallel
./build/drhen_ssm_parallel_train_bench 16 144 31 3 16
```

## Próxima pregunta de investigación

Una vez reducido el tiempo por actualización, el siguiente problema es distinto: reducir el **número de actualizaciones necesarias**. Eso requiere experimentos de eficiencia muestral (por ejemplo, escalas temporales de memoria distintas, currículo o una mejor inicialización de los mecanismos de decaimiento). Debe medirse aparte de esta optimización de ejecución, manteniendo fija la configuración computacional.
