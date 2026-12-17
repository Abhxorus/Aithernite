# P2 — PackNet en redes compartidas pequeñas (Hyena, 5 tareas, 2 semillas)

Hipótesis que probé (mía, de la introspección): una red compartida de 10–20 mil parámetros con máscaras anidadas por tarea (PackNet) podría albergar las cuatro tareas resolubles y competir en memoria con la suma de redes mínimas (52 928 B), y la poda por gradiente podría superar a la de magnitud. Diseño y criterios fijados antes de ejecutar: `datos/DISENO_P2.md`. Rótulos: [MEDIDO], [CALCULADO], [INTERPRETACIÓN], [HIPÓTESIS].

## Resultado en una línea [MEDIDO]
**Hipótesis no respaldada:** ninguna de las 7 configuraciones (3 tamaños × 2 criterios de poda + referencia de 39 808) cumple el criterio de viabilidad en ambas semillas; copia-inversa y recuperación son las tareas que fallan. El congelado fue exacto (olvido 0) en las 14 corridas.

## Configuración
`src/drhen_packnet_p2.cpp` = copia de `drhen_freeze_stack.cpp` con `--perm` (orden de tareas 0,1,2,4,3 = copy-48, copy-128, copia-inversa, recuperación, asociación al final), `--sel mag|grad` (criterio de poda) y `--sel-batches`. Igual que PackNet30: keep 0,3 por región, 20 % de pasos extra de reajuste, 3 000 pasos por fase, lote 16, lr 3e-3, una cabeza por tarea. Redes: d16·4 capas (10 576), d16·6 (15 056), d32·3 (21 520) y d32·6 (39 808, referencia solo con magnitud). Semillas 101 y 102. Criterio gradiente: w²·media(g²) sobre 64 lotes de la tarea recién entrenada.

## Resultados [MEDIDO] — precisión por símbolo tras aprender las 5 tareas (s101 / s102)
| Red | Params | Poda | copy-48 | copy-128 | copia-inversa | recuperacion | asociacion | Olvido / congelado | Viable (4 tareas ≥0,95, ambas semillas) |
|---|---|---|---|---|---|---|---|---|---|
| S10 | 10576 | mag | 0.986 / 0.998 | 1.000 / 1.000 | 0.701 / 0.657 | 0.881 / 0.614 | 0.454 / 0.504 | 0/OK,0/OK | no |
| S10 | 10576 | grad | 1.000 / 0.999 | 1.000 / 1.000 | 0.676 / 0.741 | 0.582 / 0.523 | 0.454 / 0.362 | 0/OK,0/OK | no |
| S15 | 15056 | mag | 0.999 / 0.975 | 1.000 / 1.000 | 0.622 / 0.414 | 0.870 / 0.703 | 0.507 / 0.481 | 0/OK,0/OK | no |
| S15 | 15056 | grad | 0.996 / 1.000 | 1.000 / 1.000 | 0.752 / 0.707 | 0.771 / 0.740 | 0.475 / 0.375 | 0/OK,0/OK | no |
| S21 | 21520 | mag | 1.000 / 0.838 | 1.000 / 1.000 | 0.873 / 0.934 | 0.935 / 0.796 | 0.516 / 0.517 | 0/OK,0/OK | no |
| S21 | 21520 | grad | 1.000 / 1.000 | 1.000 / 1.000 | 0.844 / 0.766 | 0.544 / 0.425 | 0.399 / 0.394 | 0/OK,0/OK | no |
| REF40 | 39808 | mag | 1.000 / 1.000 | 1.000 / 1.000 | 0.999 / 0.957 | 0.989 / 0.884 | 0.559 / 0.588 | 0/OK,0/OK | no |

Viable = las 4 tareas resolubles (copy-48, copy-128, copia-inversa, recuperación) ≥ 0,95 en ambas semillas. La asociación se informa aparte (red sola: 0,54–0,61).

## Memoria y tiempo

| Red | Params | Bytes | vs 4 redes mínimas (52 928 B) | Segundos |
|---|---|---|---|---|
| S10 | 10576 | 46270 | 0.87× | 502 / 502 |
| S15 | 15056 | 65870 | 1.24× | 684 / 682 |
| S21 | 21520 | 94150 | 1.78× | 831 / 813 |
| REF40 | 39808 | 174160 | 3.29× | 1681 / 1687 |

(Bytes [CALCULADO] = 4·N + ceil(3·N/8); referencia 4 redes mínimas de P1 = 52 928 B; con asociación vía red de 9 488 parámetros, 90 880 B. Tiempos con dos procesos en paralelo.)

## Gradiente frente a magnitud (diferencia en la media de las 4 tareas resolubles, grad − mag) [MEDIDO]

| Red | s101 | s102 |
|---|---|---|
| S10 | -0.078 | -0.002 |
| S15 | +0.007 | +0.089 |
| S21 | -0.105 | -0.094 |

Regla fijada: el gradiente es mejor solo si gana en ambas semillas y en ≥2 de 3 tamaños. Gana en ambas semillas solo en 1 de 3 tamaños (15 056) y pierde en ambas en 21 520: **no se cumple**.

## Interpretación [INTERPRETACIÓN]
- **Memoria:** solo la red de 10 576 queda por debajo de la suma de redes mínimas (0,87×) y no aprende bien copia-inversa (0,66–0,74) ni recuperación (0,52–0,88). Las que sí se acercan en precisión (21 520 → 1,78×; 39 808 → 3,29×) ocupan más. Con estas configuraciones **no se cumple el objetivo de memoria** frente a redes independientes pequeñas.
- **Más tamaño no ayuda de forma monótona:** la red de 15 056 (6 capas) rinde igual o peor que la de 10 576 en copia-inversa con magnitud (0,62/0,41). El cuello de botella parece ser el **reparto de capacidad**, no solo el tamaño [HIPÓTESIS]: con keep 0,3 fijo cada tarea recibe 30 %, 21 %, 14,7 %, 10,3 % y el 24 % restante de los pesos podables, sin relación con lo que necesita (copy-48 y copy-128 caben en 1 608 parámetros; copia-inversa necesita unos 5 000 sola; el reparto no se ajusta a eso).
- **Copy-48 y copy-128** se aprenden bien incluso en 10 576 parámetros, pero la poda puede dañar copy-48 (0,838 en 21 520 con magnitud, semilla 102), señal de que el reajuste del 20 % no siempre recupera.
- **Asociación:** 0,36–0,59 en todos los casos, igual que las redes solas; el fracaso no es de PackNet [MEDIDO en P1].
- **Gradiente (Taylor sobre la tarea) no mejora la poda de magnitud:** en A2 el gradiente era mucho mejor que azar/magnitud para elegir pesos de derivación, pero aquí es otro problema (qué pesos conservar tras un entrenamiento denso); no se transfiere [INTERPRETACIÓN].

## Qué NO prueba / pendiente
- No prueba que PackNet sea inviable en redes pequeñas: prueba que **el reparto fijo 30 %** con estos tamaños no alcanza. Una asignación por necesidad (p. ej. cupos de 1,6 k, 1,6 k, 5 k, 5 k para las cuatro tareas, o crecimiento de la capacidad hasta cumplir un umbral) queda **sin probar** [HIPÓTESIS]; sería la variable natural del siguiente experimento.
- No se exploraron otras formas de red (anchura contra profundidad se mezclan entre tamaños), ni más pasos de reajuste.

## Limitaciones y desviaciones
2 semillas; criterios de viabilidad fijados antes de ver resultados; los tamaños mezclan anchura y profundidad; orden de tareas distinto del banco original (asociación al final), por lo que la referencia de 39 808 no coincide con PackNet30 anterior (0,898 inversa y 0,962 recuperación allí; aquí 0,999/0,957 y 0,989/0,884). Durante la ejecución la sesión se reinició y se detuvo el planificador: se borraron las corridas interrumpidas (S21 gradiente y la referencia) y se relanzaron desde cero con las mismas órdenes; las 10 terminadas se conservaron. Los pesos propiedad de cada tarea (30/21/14,7/10,3/24 %) son los nominales, no se registraron por corrida. Tiempos medidos con dos procesos en paralelo.
