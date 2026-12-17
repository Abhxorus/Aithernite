# Fase B: memoria a largo plazo (6000 pasos, ~28k parámetros, semillas 1-5)

Tasas: TinyGPT 3e-3, SSM 3e-3, GRU 1e-2 (mejores de la fase A; GRU en el borde de la rejilla). Retardo 256 no se ejecutó.

| Retardo | Arquitectura | Exactitud por símbolo (semillas 1-5) | Media ± sd | Secuencia completa (media) | Tiempo medio (s) |
|---|---|---|---|---|---|
| 48 | TinyGPT | 1.000 1.000 1.000 1.000 1.000 | 1.000 ± 0.000 | 1.000 | 324 |
| 48 | SSM | 1.000 0.999 0.997 1.000 0.992 | 0.998 ± 0.003 | 0.989 | 379 |
| 48 | GRU | 0.998 1.000 1.000 1.000 0.186 | 0.837 ± 0.364 | 0.799 | 278 |
| 128 | TinyGPT | 1.000 1.000 1.000 1.000 1.000 | 1.000 ± 0.000 | 1.000 | 909 |
| 128 | SSM | 0.989 0.993 0.993 1.000 0.995 | 0.994 ± 0.004 | 0.982 | 1502 |
| 128 | GRU | 0.996 0.093 0.113 1.000 0.101 | 0.461 ± 0.491 | 0.396 | 694 |
