# Fase A: barrido de tasa de aprendizaje (semillas de validación 101 y 102, 2000 pasos, ~28k parámetros)

Métrica charlm = bits por carácter en Misma (menor mejor). Métrica copy-48 = exactitud por símbolo (mayor mejor). Valores: semilla 101 / semilla 102.

| Arquitectura | lr | charlm Misma | copy-48 símbolo |
|---|---|---|---|
| TinyGPT | 3e-4 | 1.469 / 1.538 | 0.999 / 0.727 |
| TinyGPT | 1e-3 | 0.649 / 0.635 | 1.000 / 1.000 |
| TinyGPT | 3e-3 | 0.575 / 0.576 | 1.000 / 1.000 |
| TinyGPT | 1e-2 | 0.566 / 0.569 | 1.000 / 1.000 |
| SSM | 3e-4 | 0.704 / 0.696 | 0.100 / 0.092 |
| SSM | 1e-3 | 0.585 / 0.583 | 0.099 / 0.272 |
| SSM | 3e-3 | 0.569 / 0.570 | 0.262 / 0.756 |
| SSM | 1e-2 | 0.569 / 0.567 | 0.159 / 0.182 |
| GRU | 3e-4 | 1.494 / 1.510 | 0.140 / 0.136 |
| GRU | 1e-3 | 0.629 / 0.627 | 0.187 / 0.167 |
| GRU | 3e-3 | 0.566 / 0.568 | 0.346 / 0.223 |
| GRU | 1e-2 | 0.561 / 0.560 | 0.923 / 0.890 |

Mejor lr en validación: TinyGPT 1e-2 (charlm) y 1e-3 a 1e-2 (copia); SSM 3e-3 (ambas); GRU 1e-2 (ambas, en el borde de la rejilla).
