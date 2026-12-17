# Benchmark SSM frente a TinyGPT y GRU (paso 2, v9.1)

Pasos por corrida: 2000. Semillas: 3. Tiempo total: 3199 s.

Tasa de aprendizaje fija (3e-3) para todas las arquitecturas, sin afinar. Parámetros igualados a TinyGPT en cada tarea.

| Tarea | Arquitectura | Parámetros | Métrica 1 | Métrica 2 |
|---|---|---|---|---|
| charlm | TinyGPT | 27968 | 0.568 ± 0.002 | 0.626 ± 0.013 |
| charlm | SSM | 24592 | 0.565 ± 0.003 | 0.676 ± 0.020 |
| charlm | GRU | 27871 | 0.567 ± 0.002 | 0.616 ± 0.001 |
| copy-16 | TinyGPT | 27008 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| copy-16 | SSM | 23632 | 0.990 ± 0.012 | 0.958 ± 0.049 |
| copy-16 | GRU | 26807 | 0.610 ± 0.023 | 0.205 ± 0.043 |
| copy-4 | TinyGPT | 26624 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| copy-4 | SSM | 23632 | 0.984 ± 0.019 | 0.950 ± 0.057 |
| copy-4 | GRU | 26807 | 0.782 ± 0.038 | 0.450 ± 0.076 |
| copy-48 | TinyGPT | 28032 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| copy-48 | SSM | 23632 | 0.848 ± 0.117 | 0.600 ± 0.282 |
| copy-48 | GRU | 27967 | 0.245 ± 0.053 | 0.002 ± 0.003 |

Métrica 1: charlm = bits por carácter en Misma (menor es mejor); copy = exactitud por símbolo (mayor es mejor).
Métrica 2: charlm = bits por carácter en Composicional (menor es mejor); copy = exactitud por secuencia completa (mayor es mejor).

## Diferencias pareadas por semilla

Diferencia = arquitectura - TinyGPT en la misma semilla. Con pocas semillas no hay intervalo de confianza fiable: se muestran los valores.

| Tarea | Comparación | Métrica 1 (por semilla) | Métrica 2 (por semilla) |
|---|---|---|---|
| charlm | SSM - TinyGPT | -0.002, -0.004, -0.005 | 0.055, 0.057, 0.038 |
| charlm | GRU - TinyGPT | -0.003, -0.001, -0.000 | -0.025, -0.003, -0.002 |
| copy-16 | SSM - TinyGPT | 0.000, -0.024, -0.007 | 0.000, -0.095, -0.030 |
| copy-16 | GRU - TinyGPT | -0.371, -0.415, -0.385 | -0.750, -0.835, -0.800 |
| copy-4 | SSM - TinyGPT | -0.004, -0.038, -0.004 | -0.025, -0.115, -0.010 |
| copy-4 | GRU - TinyGPT | -0.177, -0.224, -0.252 | -0.465, -0.575, -0.610 |
| copy-48 | SSM - TinyGPT | -0.021, -0.189, -0.246 | -0.080, -0.610, -0.510 |
| copy-48 | GRU - TinyGPT | -0.778, -0.792, -0.694 | -1.000, -1.000, -0.995 |
