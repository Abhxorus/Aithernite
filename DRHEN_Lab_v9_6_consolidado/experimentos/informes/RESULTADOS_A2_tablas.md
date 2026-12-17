### T-1. Tabla comparativa por semilla (precisión por símbolo; 200 secuencias en la evaluación final)

| semilla | método | T2 final | pasos a 50 % / 90 % / 99 % (sondas cada 100 pasos, 64 sec.) | Z1 en T1 | Z0 en T1 antes → después | exclusivos declarados / reales | compartidos con Z0 | entrenamiento (s) |
|---|---|---|---|---|---|---|---|---|
| 101 | A. Desde cero (solo T2) | 1.000 | 500 / 700 / 1100 | 0.056 | 1.000 → 1.000 | 39808 / 38,048 | 1,760 | 236 |
| 101 | B. Derivación por gradiente | 0.753 | 500 / -1 / -1 | 0.100 | 1.000 → 1.000 | 910 / 910 | 38,898 | 246 |
| 101 | C. Derivación aleatoria | 0.242 | -1 / -1 / -1 | 0.236 | 1.000 → 1.000 | 910 / 910 | 38,898 | 240 |
| 101 | D. Derivación por magnitud | 0.310 | -1 / -1 / -1 | 0.116 | 1.000 → 1.000 | 910 / 910 | 38,898 | 232 |
| 102 | A. Desde cero (solo T2) | 0.999 | 500 / 900 / 1800 | 0.052 | 1.000 → 1.000 | 39808 / 38,048 | 1,760 | 249 |
| 102 | B. Derivación por gradiente | 0.619 | 300 / -1 / -1 | 0.165 | 1.000 → 1.000 | 910 / 910 | 38,898 | 247 |
| 102 | C. Derivación aleatoria | 0.246 | -1 / -1 / -1 | 0.226 | 1.000 → 1.000 | 910 / 910 | 38,898 | 248 |
| 102 | D. Derivación por magnitud | 0.280 | -1 / -1 / -1 | 0.254 | 1.000 → 1.000 | 910 / 910 | 38,898 | 234 |

(-1 = umbral no alcanzado en las sondas.)

### T-2. Curva de aprendizaje en T2 (precisión en 64 secuencias fijas)

| semilla | método | 100 | 200 | 300 | 500 | 800 | 1000 | 1500 | 2000 | 3000 |
|---|---|---|---|---|---|---|---|---|---|---|
| 101 | A. Desde cero (solo T2) | 0.10 | 0.19 | 0.33 | 0.61 | 0.95 | 0.96 | 1.00 | 1.00 | 1.00 |
| 101 | B. Derivación por gradiente | 0.12 | 0.43 | 0.44 | 0.53 | 0.53 | 0.54 | 0.63 | 0.70 | 0.75 |
| 101 | C. Derivación aleatoria | 0.11 | 0.13 | 0.13 | 0.17 | 0.19 | 0.21 | 0.24 | 0.25 | 0.27 |
| 101 | D. Derivación por magnitud | 0.11 | 0.12 | 0.20 | 0.26 | 0.27 | 0.27 | 0.29 | 0.29 | 0.32 |
| 102 | A. Desde cero (solo T2) | 0.11 | 0.09 | 0.18 | 0.56 | 0.88 | 0.95 | 0.98 | 1.00 | 1.00 |
| 102 | B. Derivación por gradiente | 0.35 | 0.45 | 0.52 | 0.52 | 0.56 | 0.56 | 0.57 | 0.61 | 0.64 |
| 102 | C. Derivación aleatoria | 0.10 | 0.10 | 0.12 | 0.14 | 0.17 | 0.18 | 0.22 | 0.25 | 0.25 |
| 102 | D. Derivación por magnitud | 0.10 | 0.13 | 0.21 | 0.23 | 0.25 | 0.27 | 0.31 | 0.32 | 0.30 |

### T-3. Memoria real y costes

| semilla | método | bytes de Z0 | archivo de Z1 (bytes) | Z0 + Z1 almacenados | dos redes completas | ahorro frente a dos redes | reconstruir Z1 (µs) | cambiar Z0↔Z1 (µs) | inferencia 200 sec. T2 / Z0 en T1 (s) |
|---|---|---|---|---|---|---|---|---|---|
| 101 | A. Desde cero (solo T2) | 159,232 | 159,232 | 318,464 | 318,464 | 0.0 % | 15.4 | 12.3 | 0.37 / 0.32 |
| 101 | B. Derivación por gradiente | 159,232 | 7,288 | 166,520 | 318,464 | 47.7 % | 3.4 | 0.2 | 0.30 / 0.34 |
| 101 | C. Derivación aleatoria | 159,232 | 7,288 | 166,520 | 318,464 | 47.7 % | 3.9 | 0.7 | 0.44 / 0.46 |
| 101 | D. Derivación por magnitud | 159,232 | 7,288 | 166,520 | 318,464 | 47.7 % | 4.1 | 0.6 | 0.41 / 0.41 |
| 102 | A. Desde cero (solo T2) | 159,232 | 159,232 | 318,464 | 318,464 | 0.0 % | 22.5 | 18.0 | 0.38 / 0.40 |
| 102 | B. Derivación por gradiente | 159,232 | 7,288 | 166,520 | 318,464 | 47.7 % | 3.6 | 0.4 | 0.31 / 0.41 |
| 102 | C. Derivación aleatoria | 159,232 | 7,288 | 166,520 | 318,464 | 47.7 % | 3.5 | 0.4 | 0.40 / 0.33 |
| 102 | D. Derivación por magnitud | 159,232 | 7,288 | 166,520 | 318,464 | 47.7 % | 3.8 | 0.5 | 0.29 / 0.45 |

### T-4. Integridad (1 = superada) y hashes

| semilla | método | Z0 hash intacto | compartidos = Z0 bit a bit | Z0 reevaluada igual | Z1 reconstruida = efectiva bit a bit | guardar/cargar da mismos resultados | aislamiento | exclusivos reales = declarados | hash Z0 antes = después |
|---|---|---|---|---|---|---|---|---|---|
| 101 | scratch | 1 | n/a | 1 | 1 | 1 | 1 | n/a | 1 (e95133098e27166c) |
| 101 | grad | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 (e95133098e27166c) |
| 101 | rand | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 (e95133098e27166c) |
| 101 | mag | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 (e95133098e27166c) |
| 102 | scratch | 1 | n/a | 1 | 1 | 1 | 1 | n/a | 1 (24c567396f84bbae) |
| 102 | grad | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 (24c567396f84bbae) |
| 102 | rand | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 (24c567396f84bbae) |
| 102 | mag | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 (24c567396f84bbae) |