# DRHEN Lab consolidado — inventario de arquitecturas (14 dic 2026)

Base: última copia del laboratorio (SSM v9.5 + Hyena v9.6 + `HyenaStackLM`). **Nada de la copia original se modificó**; esta es una copia nueva. Los únicos cambios respecto a ella:
1. `CMakeLists.txt`: se registran `hyena_tests` y `hyena_stack_tests` en la lista de pruebas (existían pero no estaban en CMake) y se añade la opción `DRHEN_BUILD_EXPERIMENTS` (ON por defecto) que compila `experimentos/` (solo cabeceras; no enlaza ni altera el laboratorio).
2. Carpeta nueva `experimentos/` con el código, datos mínimos, scripts e informes de Hyena, pila congelada y 3DSC.

Las ramas 3DSC **no están integradas en el núcleo del laboratorio** (restricción acordada); viven en `experimentos/` y usan solo las cabeceras.

## Verificación hecha para este paquete [MEDIDO, esta sesión]
Entorno: Linux, GCC 13.3, CMake, `-O2/Release`, C++20, visualizador desactivado (`-DDRHEN_BUILD_VISUALIZER=OFF`). MSVC no certificado.
- Compilación completa desde cero: **0 errores**. 11 avisos, todos `-Wstringop-overflow` de la biblioteca estándar de GCC 13 (falso positivo en `memset`), ninguno en código propio.
- `ctest`: **15/15 pasan** (core, env, skill_world, inference, delay, arch_lab, tf, ssm, ssm_step, hyena, hyena_stack, 4 episode_profile) **más `learning_tests` (170 s) pasa**.
- Los 14 programas de `experimentos/` compilan. Humo (100 pasos, 1 semilla) ejecutado con éxito en: multitask, freeze_stack (plain y packnet), freeze_stack v1 y v2, diag_hyena, derive, derive2, derive3, memdim_test, route_bench, route_bench2, route_bench2_it1, minsize y portab. Una prueba de humo solo demuestra que el programa corre y escribe resultados; **no reproduce los resultados completos**, que requieren las corridas largas (3 000 pasos por fase, varias semillas).

## Arquitecturas incluidas

| # | Arquitectura / línea | Dónde | Estado verificado | Resultado clave (informe) |
|---|---|---|---|---|
| 1 | Núcleo neuronal de pulsos (SNN), agente, mundos | `src/`, `include/drhen/*.hpp` | `core_tests`, `env_tests`, `learning_tests`, `skill_world_tests`, `inference_tests`, `delay_tests` pasan | `docs/` históricos |
| 2 | Neural Architecture Lab (codificadores, decodificadores, retardos, e-prop, event-driven, control MLP) | `include/drhen/lab/`, `src/lab/`, `apps/drhen_arch_lab.cpp` | `arch_lab_tests` pasa | `docs/neural_architecture_lab.md` |
| 3 | Controles secuenciales: TinyGPT (transformer), GRU, MLP-LM | `include/drhen/tf/` | `tf_tests` pasa | `docs/transformer_lab.md` |
| 4 | SSM selectivo (v9.1–v9.5, multiescala experimental) | `include/drhen/ssm/`, `apps/drhen_ssm_*` | `ssm_tests`, `ssm_step_tests` pasan | `docs/ssm_paso1.md`, `ssm_paso2.md` |
| 5 | Hyena (operador de convolución larga) `HyenaLM` | `include/drhen/hyena/hyena_lm.hpp` | `hyena_tests` pasa | `experimentos/informes` y raíz del paquete previo |
| 6 | `HyenaStackLM` (pila de capas con cabezas por tarea, banco de cinco tareas) | `include/drhen/hyena/hyena_stack_lm.hpp` | `hyena_stack_tests` pasa | `experimentos/informes/RESULTADOS_pila_congelada.md` |
| 7 | Pila congelada: PackNet30/50, apilado, EWC, replay | `experimentos/hyena/drhen_freeze_stack*.cpp` | compila y corre (humo) | PackNet30: 0,885 de media sobre 5 tareas, olvido 0 (3 semillas) |
| 8 | 3DSC — dimensión de memoria (almacenamiento completo / diferencial / disperso) | `experimentos/3dsc/drhen_memdim_test.cpp` | humo OK | Los 4 formatos reproducen exactos; ver `RESULTADOS_M1_memoria.md` |
| 9 | 3DSC — enrutamiento y abstención | `experimentos/3dsc/drhen_route_bench*.cpp` | humo OK | Resultado mixto/negativo en abstención: `RESULTADOS_abstencion.md` |
| 10 | 3DSC — derivación Z0→Z1 (A, A2, A3, curva de presupuesto) | `experimentos/3dsc/drhen_derive{,2,3}.cpp` | humo OK | Funciona con tareas parecidas; no con asociación en K≤3 000: `RESULTADOS_A*_*.md` |
| 11 | Línea base de red mínima por tarea (P1) | `experimentos/3dsc/drhen_minsize.cpp` | humo OK | Redes de 1 608–5 008 parámetros resuelven 4 de 5 tareas |
| 12 | Portabilidad de z (deltas sobre otras bases) | `experimentos/3dsc/drhen_portab.cpp` | humo OK (usa `derrun3/` de los informes) | Delta solo vale sobre su Z0 |

## Conclusión honesta sobre «funcionan»
- Cada pieza **compila y corre** en la versión actual y las pruebas automáticas pasan.
- Los resultados de investigación se reproducen **solo con las corridas largas**; en esta sesión no se repitieron todos. Hay una limitación conocida: la Z0 reentrenada con el binario actual es determinista pero no bit a bit idéntica a corridas anteriores (se anotó en A2).
- Fuera de este paquete: **Gaming v0.2** (Python, ViZDoom + PPO) es un proyecto aparte, ya entregado (`DRHEN_Gaming_v0_2.zip`), que requiere Windows y no pude ejecutar aquí; no se incluye por no estar verificado.
- Resultados de varios experimentos son negativos o parciales (ver informes); «funciona» significa «compila y se ejecuta», no «cumple el objetivo de memoria».

## Cómo compilar y probar
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DDRHEN_BUILD_VISUALIZER=OFF
cmake --build build -j2
ctest --test-dir build --output-on-failure
```
Los ejecutables de experimentos quedan en `build/experimentos/`.

## Cómo ejecutar los experimentos (desde un directorio de trabajo con los datos)
```bash
cp -r experimentos/datos/models . ; mkdir -p derrun/s101 derrun/s102
cp experimentos/datos/Z0/s101/Z0.bin derrun/s101/ ; cp experimentos/datos/Z0/s102/Z0.bin derrun/s102/
B=build/experimentos
# pila congelada (entrena y guarda un modelo PackNet30; 3000 pasos por fase)
$B/drhen_freeze_stack --strategy packnet --keep 0.3 --seed 101 --steps 3000 --probe 100 --save models/s101 --out fsrun/packnet30_s101
# 3DSC: memoria, enrutamiento (ojo: --models recibe el directorio de la semilla)
$B/drhen_memdim_test --models models/s101 --seed 101 --out md
$B/drhen_route_bench2 --models models/s101 --seed 101 --out rb2 --it2
# derivacion A3 (T2 = asociacion), A2 (copia-inversa), A (copy-128)
$B/drhen_derive3 --seed 101 --models models --z0 derrun/s101/Z0.bin --variants scratch,grad --budget 1000 --out derrun3/K1000/s101
$B/drhen_derive2 --seed 101 --models models --z0 derrun/s101/Z0.bin --out derrun2/s101
# linea base de red minima
$B/drhen_minsize --seed 101 --out minsize
```
`drhen_derive` y `drhen_derive2/3` esperan `models/s<semilla>/alloc.bin` (incluido para 101–103) y, con `--z0`, el `Z0.bin` de la semilla. `drhen_portab` toma como argumentos el directorio de salida de A3 y el de Z0 (`derrun3 derrun portab.csv`); esos datos están en los zips de entrega de cada experimento, no en este paquete.
