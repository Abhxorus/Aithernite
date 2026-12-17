# DRHEN v9.3 experimental: checkpointing y scan SSM por bloques

## Base y alcance

Base de trabajo: DRHEN v9.1 completo + los cambios del overlay DRHEN v9.2 SSM incremental aportado en esta conversación. Se preserva el comportamiento por defecto: `checkpoint_stride=0` y `ssd_chunk_size=0` mantienen el scan secuencial y la caché completa.

Esta entrega añade dos rutas opt-in:

1. **Backward con checkpointing del estado recurrente.** El forward conserva `S[0], S[stride], S[2*stride], ...`. Durante el backward reconstruye los estados del chunk actual y los recorre en reversa. No almacena toda la trayectoria `S_t`.
2. **Scan SSD-style por bloques.** Dentro de cada chunk usa la forma dual de la recurrencia, calcula los productos de decaimiento mediante prefijos logarítmicos y conserva la recurrencia exacta para transferir el estado entre chunks.

La ruta SSD es una implementación de referencia escalar en C++; no es todavía el kernel SSD/Flash optimizado de Mamba-2 con GEMM/tensor cores.

## Archivos modificados

- `include/drhen/ssm/selective_ssm.hpp`
  - `Cache::state_checkpoints` y contador de memoria retenida.
  - overload de `forward(..., checkpoint_stride, ssd_chunk_size)`.
  - recomputación chunk a chunk durante el backward.
  - forma dual SSD-style con acumulación logarítmica.
- `include/drhen/ssm/ssm_lm.hpp`
  - `LMConfig::checkpoint_stride` y `LMConfig::ssd_chunk_size`.
  - métricas `training_cache_bytes()` y `recurrent_state_cache_bytes()`.
  - integración opcional del nuevo modo en el modelo completo.
- `apps/drhen_ssm_bench_v2.cpp`
  - opciones `--checkpoint-stride` y `--ssd-chunk`.
- `apps/drhen_ssm_train_kernel_bench.cpp`
  - benchmark forward+backward para copy-48/128/256.
- `tests/ssm_tests.cpp`
  - equivalencia de logits/gradientes entre scan secuencial y SSD+checkpoint.
- `CMakeLists.txt`
  - targets de benchmark v2, generación incremental y entrenamiento SSM; registra `ssm_step_tests` en CTest.

## Validación

Entorno de compilación: Linux, GCC 14.2, C++20, Release (`-O2`), CPU Intel Xeon Platinum 8573C. No se usó CUDA, BLAS ni kernels multihilo en la ruta SSD.

- `ssm_tests`: **11/11** correctas (incluye las nueve pruebas previas y dos nuevas).
- `ssm_step_tests`: **6/6** configuraciones `step == forward`, diferencia máxima observada `0.000e+00`.
- `ctest -R '^(ssm_tests|ssm_step_tests)$'`: **2/2** targets pasados.
- `drhen_ssm_bench_v2`: compilado y smoke test con SSM, checkpoint stride 16 y SSD chunk 8; el proceso completó. Se usaron 150 pasos, por lo que esa corrida solo verifica integración, no rendimiento de aprendizaje.
- `drhen_ssm_gen_bench`: recompilado y ejecutado después de los cambios.
- `git apply --check`: el patch se aplicó correctamente a una copia limpia de la base v9.2.

La prueba de gradiente por diferencias finitas del bloque y del modelo completo sigue pasando. Las dos nuevas pruebas comparan el camino optimizado contra el secuencial. En doble precisión, checkpointing reproduce la ruta secuencial; SSD presenta diferencias de redondeo de hasta `1.8e-7` en gradientes float en el benchmark, sin diferencias de pérdida por encima de la tolerancia de equivalencia.

## Memoria retenida: scan secuencial frente a checkpoint stride 16

Modelo: vocab 12, dimensión 64, 3 capas, 4 cabezas, head_dim 8, estado 16, convolución 3; batch 16. La longitud es la longitud de entrada de las tareas de copia.

| Tarea | Secuencia | Caché de activaciones completa | Con checkpoint 16 | Reducción total | Caché de estados completa | Con checkpoint 16 | Reducción de estados |
|---|---:|---:|---:|---:|---:|---:|---:|
| copy-48 | 64 | 12,300 KiB | 6,540 KiB | 46.8 % | 6,240 KiB | 480 KiB | 92.3 % |
| copy-128 | 144 | 27,555 KiB | 14,595 KiB | 47.0 % | 13,920 KiB | 960 KiB | 93.1 % |
| copy-256 | 272 | 51,963 KiB | 27,483 KiB | 47.1 % | 26,208 KiB | 1,728 KiB | 93.4 % |

Son capacidades aproximadas de los buffers retenidos tras `forward()`. No son RSS ni pico total del proceso: excluyen parámetros, gradientes, temporales de `backward()`, allocator y overhead de objetos. La reducción global es menor que la reducción de `S`, porque el resto de las activaciones se sigue guardando.

## Coste de entrenamiento

Benchmark de un hilo, batch 16, mediana de 9 iteraciones forward+backward, fijado a un núcleo con `taskset`. Se mide el kernel del modelo completo; no se incluye `AdamW` ni generación de batches.

| Longitud | Tarea | Scan secuencial completo | Checkpoint 16 | SSD chunk 8, full state | SSD chunk 16, full state |
|---:|---|---:|---:|---:|---:|
| 64 | copy-48 | 37.114 ms | 35.844 ms | 39.521 ms | 40.817 ms |
| 144 | copy-128 | 85.305 ms | 83.275 ms | 92.341 ms | 94.460 ms |
| 272 | copy-256 | 164.643 ms | 185.532 ms | 198.657 ms | 189.617 ms |

Una corrida no demuestra una mejora de velocidad del checkpointing: queda cerca del baseline en 64 y 144 tokens, y es 12.7 % más lento en 272. Su ventaja demostrada en esta prueba es memoria.

El SSD-style escalar no acelera el entrenamiento en este entorno: queda entre aproximadamente 4 % y 21 % más lento que el scan secuencial en las configuraciones full-state de esta medición. El modo SSD+checkpoint tampoco mostró una mejora consistente. El método por bloques hace trabajo cuadrático dentro de cada chunk; sin multiplicaciones matriciales optimizadas, SIMD específico o GPU, no reproduce la ventaja de rendimiento publicada para kernels Mamba-2.

Por ese motivo, **no se recomienda activar `ssd_chunk_size` para entrenar en CPU por ahora**. Se conserva como prototipo verificable para orientar una futura implementación matricial optimizada.

## Inferencia incremental: verificación después del cambio

El benchmark `drhen_ssm_gen_bench` volvió a pasar. En esta ejecución: SSM aproximadamente 9.9–11.4 µs/token hasta 4096 tokens; TinyGPT de 27 µs/token en la primera ventana hasta 370 µs/token en la última. El estado SSM permanece en 1,920 floats; la KV cache llega a 491,520 floats.

**Advertencia importante de equidad:** el código del benchmark configura TinyGPT con `max_seq=4096`, lo que incluye embeddings posicionales y eleva el modelo a 157,056 parámetros, frente a 28,036 del SSM. Por tanto, el crecimiento con el contexto y el estado fijo del SSM quedan ilustrados, pero el cociente de latencia no es una comparación a igual número de parámetros. La primera ventana también incluye el coste de `step()` de TinyGPT y sus asignaciones temporales, advertido por el propio benchmark.

## Uso

Con el árbol v9.2 actualizado mediante el patch:

```bash
cmake -S . -B build -DDRHEN_BUILD_VISUALIZER=OFF -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --target ssm_tests ssm_step_tests drhen_ssm_bench_v2 drhen_ssm_train_kernel_bench -j
ctest --test-dir build -R '^(ssm_tests|ssm_step_tests)$' --output-on-failure
```

Checkpointing sin SSD. Ejecutar las arquitecturas por separado para mantener la mejor tasa de aprendizaje elegida en la fase A:

```bash
build/drhen_ssm_bench_v2 --no-char --steps 6000 --seeds 5 --seed-start 201 --delays 48,128,256 --archs t --lr 1e-3 --out reports/ssm_v93_tiny
build/drhen_ssm_bench_v2 --no-char --steps 6000 --seeds 5 --seed-start 201 --delays 48,128,256 --archs s --lr 3e-3 --checkpoint-stride 16 --out reports/ssm_v93_ssm
build/drhen_ssm_bench_v2 --no-char --steps 6000 --seeds 5 --seed-start 201 --delays 48,128,256 --archs g --lr 1e-2 --out reports/ssm_v93_gru
```

La ruta SSD de referencia se puede activar añadiendo `--ssd-chunk 8` al comando SSM, pero no se recomienda para entrenamiento CPU hasta disponer de un kernel matricial optimizado.

## Conclusión

El checkpointing sí aporta una mejora clara de memoria: reduce aproximadamente a una quinceava parte la caché dedicada al estado recurrente, y alrededor de la mitad la caché total de activaciones. El tiempo queda cercano al scan base, con una penalización ocasional para secuencias largas.

La forma SSD por bloques es matemáticamente equivalente y pasa las pruebas de salida/gradiente, pero esta implementación escalar no ofrece la aceleración buscada. La siguiente optimización útil no es aumentar chunks ni activar este modo por defecto: es vectorizar/matricializar los productos internos o crear un kernel CUDA/BLAS que explote la estructura por bloques.
