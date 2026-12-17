# Estabilidad del SSM en copy-48 (semillas 101-105, 2000 pasos, lr 3e-3, 3 capas d=64 N=16, 28k parámetros)

Exactitud final por símbolo por semilla (101..105) y pasos hasta superar 50 % (medido cada 100 pasos en un lote de evaluación aparte).

| Variante | Final por semilla | Media | Pasos a 50 % |
|---|---|---|---|
| base | 0.26 0.76 0.33 0.30 0.97 | 0.525 | - 1100 - - 800 |
| init (emb std 0.02, W_out/sqrt(capas)) | 0.12 0.35 0.21 0.54 0.21 | 0.287 | - - - 1600 - |
| sched (calentamiento 5 %, lr mínima 30 %) | 0.32 0.91 0.40 0.95 0.93 | 0.703 | - 800 - 1200 700 |
| both | 0.11 0.93 0.50 0.39 0.20 | 0.426 | - 1100 - - - |

Control: semillas 101 y 102 con 6000 pasos (base): 0.988 y 0.990.
