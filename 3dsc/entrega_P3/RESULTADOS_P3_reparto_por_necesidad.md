# P3 — PackNet con reparto de capacidad por necesidad (red de 21 520 parámetros)

Hipótesis (de P2): el fallo de P2 se debe sobre todo al reparto fijo de capacidad (keep 0,3), no solo al tamaño. Diseño y criterios fijados antes de ejecutar: `datos/DISENO_P3.md`. Programa `src/drhen_packnet_p3.cpp` = P2 + `--keeps` (fracción conservada por fase: 0,0923 / 0,1017 / 0,3525 / 0,5443, que equivale a ≈1 608 / 1 608 / 5 008 / 5 008 pesos propios y 4 192 para asociación). Resto idéntico a P2 (d32·3 capas, magnitud, 3 000 pasos por fase, 20 % de reajuste, orden copy-48, copy-128, copia-inversa, recuperación, asociación; semillas 101 y 102).

## Resultado en una línea [MEDIDO]
**Hipótesis respaldada a medias:** el reparto por necesidad mejora mucho copia-inversa y recuperación, pero **rompe copy-48** (la primera tarea queda con solo el 9 % de los pesos). No cumple el criterio de viabilidad.

## Resultados [MEDIDO] — precisión por símbolo tras aprender las 5 tareas (s101 / s102)
| Reparto (red 21 520) | copy-48 | copy-128 | copia-inversa | recuperación | asociación | Olvido / congelado |
|---|---|---|---|---|---|---|
| P3 por necesidad | 0,746 / 0,366 | 1,000 / 0,987 | 0,981 / 0,933 | 1,000 / 1,000 | 0,515 / 0,529 | 0 / OK |
| P2 geométrico 30 % (magnitud) | 1,000 / 0,838 | 1,000 / 1,000 | 0,873 / 0,934 | 0,935 / 0,796 | 0,516 / 0,517 | 0 / OK |

Criterio de viabilidad (4 tareas resolubles ≥0,95 en ambas semillas): **no se cumple** (copy-48 0,75 / 0,37; copia-inversa 0,93 en la semilla 102).

## Interpretación [INTERPRETACIÓN]
- **Respaldado:** dar a cada tarea la capacidad que necesita mejora las tareas tardías: recuperación pasa de 0,94/0,80 a 1,00/1,00 y copia-inversa de 0,87/0,93 a 0,98/0,93 con la misma red. Esto apoya que el reparto fijo era un cuello de botella.
- **Roto por el otro extremo:** copy-48 queda en 0,75/0,37. Se entrena densa y luego se poda al 9 % (1 608 de 17 424); el reajuste del 20 % no lo recupera. La tarea sola cabe en 1 608 parámetros entrenada desde cero (P1), pero **podar un entrenamiento denso hasta ese tamaño no es lo mismo** [INTERPRETACIÓN; no se ha probado una fracción mayor para la primera tarea].
- **Memoria:** aunque hubiera sido viable, 94 150 B (4·N + 3·N/8) son 1,78× las 4 redes mínimas (52 928 B): los 21 520 parámetros incluyen cabezas, embeddings y normas fuera de los pesos podables. El objetivo de memoria sigue sin cumplirse con este esquema.
- **Asociación:** 0,52–0,53, igual que en todos los casos anteriores.

## Hipótesis abiertas (no probadas aquí)
- Una fracción mayor para la primera tarea (p. ej. 20–30 %) o más pasos de reajuste podrían arreglar copy-48 sin dañar las demás: no se probó para no añadir variantes sin tu aprobación.
- Entrenar cada tarea con presupuesto fijo desde el inicio (en vez de denso y podar) cambiaría la mecánica de PackNet.

## Limitaciones y desviaciones
2 semillas; una sola red y un solo reparto; cupos tomados de las redes mínimas de P1 (no optimizados); sin ajustes por semilla; congelado verificado; tiempos con dos procesos en paralelo (~104–107 s por fase).
