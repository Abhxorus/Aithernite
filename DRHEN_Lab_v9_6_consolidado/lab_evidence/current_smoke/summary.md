# Benchmark SSM frente a TinyGPT y GRU (paso 2, v9.1)

Pasos por corrida: 150. Semillas: 1. Batch copy: 2. Tiempo total: 2 s.

Inicialización temporal SSM: multiescala log-espaciada sin atenuación dr.

Tasa de aprendizaje fija (3e-3) para todas las arquitecturas, sin afinar. Parámetros igualados a TinyGPT en cada tarea.

| Tarea | Arquitectura | Parámetros | Métrica 1 | Métrica 2 |
|---|---|---|---|---|
| copy-4 | SSM | 26744 | 0.123 ± 0.000 | 0.000 ± 0.000 |

Métrica 1: charlm = bits por carácter en Misma (menor es mejor); copy = exactitud por símbolo (mayor es mejor).
Métrica 2: charlm = bits por carácter en Composicional (menor es mejor); copy = exactitud por secuencia completa (mayor es mejor).

## Diferencias pareadas por semilla

Diferencia = arquitectura - TinyGPT en la misma semilla. Con pocas semillas no hay intervalo de confianza fiable: se muestran los valores.

| Tarea | Comparación | Métrica 1 (por semilla) | Métrica 2 (por semilla) |
|---|---|---|---|
