# P1 — Línea base correcta de memoria: la red más pequeña que aprende cada tarea sola

**Motivo.** En la introspección señalé que todos los ahorros de memoria se comparaban contra «n redes completas de 39 808 parámetros» y que nunca medimos la línea base correcta. P1 la mide. Rótulos: [MEDIDO], [CALCULADO], [INTERPRETACIÓN], [HIPÓTESIS].

## Protocolo
Programa independiente `src/drhen_minsize.cpp` (cabecera, banco de tareas, evaluación y planificador de lr copiados de A3; nada original modificado). Cada tarea se entrena **sola**, con una cabeza, desde cero, 3 000 pasos, lote 16, lr 3e-3 (mismo AdamW y programa de lr), semillas 101 y 102, evaluación final de 200 secuencias. Cinco tamaños (d_model, capas, ancho de filtro): A (8, 2, 8) = 1 608 parámetros; B (16, 2, 16) = 5 008; C (16, 4, 16) = 9 488; D (32, 2, 16) = 13 248; E (32, 6, 16) = 37 632 (la red de las corridas de 6 capas con una cabeza).
Criterio de «red mínima» fijado antes del análisis final (el script de resumen se escribió con las corridas en marcha, tras ver los tamaños A y B): el menor tamaño con precisión ≥ 0,95 en **ambas** semillas; secundario ≥ 0,885 (la media de PackNet30).

## Resultados [MEDIDO] — precisión por símbolo (s101 / s102)
| Tarea | A_d8_L2_w8 (1608 p.) | B_d16_L2_w16 (5008 p.) | C_d16_L4_w16 (9488 p.) | D_d32_L2_w16 (13248 p.) | E_d32_L6_w16 (37632 p.) |
|---|---|---|---|---|---|
| copy-48 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | — |
| copy-128 | 1.000 / 0.999 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | — |
| copia-inversa | 0.586 / 0.309 | 1.000 / 0.993 | 1.000 / 1.000 | 0.998 / 1.000 | — |
| asociacion | 0.367 / 0.349 | 0.412 / 0.600 | 0.540 / 0.604 | 0.583 / 0.611 | 0.605 / 0.594 |
| recuperacion | 0.999 / 0.438 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | — |


Pasos hasta el 90 % y tiempos: `datos/RESULTADOS_P1_tablas.md` (tabla M-2) y `datos/minsize.csv`. Entrenamientos de 10 a 280 s según tarea y tamaño.

**Red mínima por tarea (criterio ≥0,95 en ambas semillas):** copy-48 y copy-128: 1 608 parámetros (6 432 B). Copia-inversa y recuperación: 5 008 (20 032 B). Asociación: **ninguna** (máximo 0,59–0,61, ya con 13 248 o 37 632 parámetros). El criterio secundario da el mismo resultado.

## Comparación de memoria [CALCULADO a partir de lo medido]
| Esquema | Parámetros | Bytes | Calidad |
|---|---|---|---|
| Cinco redes completas de 39 808 (referencia usada hasta ahora) | 199 040 | 796 160 | — |
| **4 redes mínimas** (copy-48, copy-128, inversa, recuperación) | 13 232 | 52 928 | ≈1,0 en las 4 |
| 4 mínimas + asociación con red C (9 488; 0,54 / 0,60) | 22 720 | 90 880 | ≈1,0 en 4 y ≈0,57 en asociación |
| 4 mínimas + asociación con red E (37 632; 0,61 / 0,59) | 50 864 | 203 456 | ídem (≈0,60) |
| **PackNet30, una red de 39 808** | 39 808 | 159 232 | por tarea 1,00 / 1,00 / 0,898 / 0,565 / 0,962 (media 0,885) |

(Los valores de PackNet30 son de las corridas anteriores, 3 semillas; la asociación 0,565 es comparable a lo que alcanza una red sola de 9–13 mil parámetros.)

## Interpretación [INTERPRETACIÓN]
- Frente a redes del tamaño adecuado, **PackNet30 de 39 808 parámetros no ahorra memoria: ocupa 1,75× (frente a 22 720) a 3× (frente a 13 232 sin asociación) más** y además rinde peor en copia-inversa (0,898 frente a ≈1,0) y recuperación (0,962 frente a 1,0). El «78 % menos» de M1 y el «41–74 % menos» de la derivación se medían contra una línea base inflada: eran ciertos frente a cinco redes completas, pero esa no es la alternativa razonable.
- Esto confirma y agrava la debilidad que anuncié: el objetivo de reducción de memoria **no se cumple con las configuraciones probadas** frente a un conjunto de redes pequeñas independientes.
- Las tareas copy-48 y copy-128 caben en 1 608 parámetros: cualquier delta de derivación de cientos de parámetros sobre una Z0 de 39 808 es mayor, en total, que una red independiente de 1 608.
- La asociación no se aprende bien en ningún tamaño con este protocolo (3 000 pasos): el fallo de A3 (0,37–0,45) no es específico de la derivación, y la línea base «desde cero» de A3 (0,61) era el techo de este protocolo [MEDIDO en D y E: 0,58–0,61].
- Las redes pequeñas independientes necesitan además saber qué tarea toca (mismo problema de enrutamiento que PackNet/3DSC) [INTERPRETACIÓN].

## Lo que esto NO prueba / hipótesis abiertas
- [HIPÓTESIS] PackNet o 3DSC podrían ganar si la **propia red compartida es pequeña** (p. ej. 10–20 mil parámetros): el esquema de máscaras anidadas en una red pequeña que albergue las cuatro tareas resolubles debería competir con la suma de mínimas (13 232). No se ha probado; P1 solo establece el umbral que habría que batir.
- Compartición real: tareas parecidas (copy-48 / copy-128) podrían compartir casi todo y costar poco más que una sola; no medido en redes mínimas.
- Solo 2 semillas, 3 000 pasos por tarea, una sola familia de arquitectura (Hyena de 5 tamaños), y no se exploró el tamaño entre A y B para copia-inversa ni entre las redes más grandes para asociación.

## Desviaciones y avisos
- E (37 632) se corrió **solo para asociación**, no para las otras 4 tareas (ya resueltas por tamaños menores; no afecta a la «red mínima»; ahorro de ~40 min).
- El CSV tiene una fila de cabecera repetida (la reanudación abrió el archivo en modo añadir); el resumen la ignora.
- Semilla de datos por tarea: `semilla·104729 + tarea·13 + 1` (distinta de la de la pila secuencial); no se ajustó nada por semilla.
- No se midió RAM de proceso ni tiempos de inferencia; los bytes son float32 de los parámetros.
