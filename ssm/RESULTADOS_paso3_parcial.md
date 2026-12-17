# Paso 3 (parcial): presupuesto igualado y pérdida composicional por flag

Código: drhen_ssm_bench_v2.cpp (copia de apps/drhen_ssm_bench.cpp con: ssm_cfg ampliado, --ssm-budget, --lr, --delays, --archs, --seed-start,
bits Composicional separados por flag). 2000 pasos, lr 3e-3 sin afinar, GCC 13.3 -O2.

## copy-48, SSM (semillas 1-3, exactitud por símbolo / secuencia completa)
| Config | Parámetros | S1 | S2 | S3 | Media símbolo |
|---|---|---|---|---|---|
| Paso 2: 4 capas, d32, N32 | 23632 | 0.979/0.92 | 0.811/0.39 | 0.754/0.49 | 0.848 |
| Igualado: 3 capas, d64, N16 | 28036 | 1.000/1.00 | 0.979/0.91 | 0.956/0.815 | 0.978 |
| Ampliado: 6 capas, d32, 8 cab., N8 | 44912 | 0.906/0.60 | 0.767/0.215 | 0.272/0.00 | 0.648 |
TinyGPT (28032): 1.000 en las 3 semillas.

## charlm, 1 semilla, bits en Composicional
| Modelo | Todo | Solo flag=1 (combinaciones nuevas) | Solo flag=0 |
|---|---|---|---|
| TinyGPT | 0.641 | 1.143 | 0.517 |
| SSM (27980 par.) | 0.675 | 1.316 | 0.517 |
| GRU | 0.616 | 1.024 | 0.515 |
