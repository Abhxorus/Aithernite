### P-1 Precisión final por tarea (s101 / s102), tras aprender las 5 tareas

| Red | Params | Poda | copy-48 | copy-128 | copia-inversa | recuperacion | asociacion | Olvido / congelado | Viable (4 tareas ≥0,95, ambas semillas) |
|---|---|---|---|---|---|---|---|---|---|
| S10 | 10576 | mag | 0.986 / 0.998 | 1.000 / 1.000 | 0.701 / 0.657 | 0.881 / 0.614 | 0.454 / 0.504 | 0/OK,0/OK | no |
| S10 | 10576 | grad | 1.000 / 0.999 | 1.000 / 1.000 | 0.676 / 0.741 | 0.582 / 0.523 | 0.454 / 0.362 | 0/OK,0/OK | no |
| S15 | 15056 | mag | 0.999 / 0.975 | 1.000 / 1.000 | 0.622 / 0.414 | 0.870 / 0.703 | 0.507 / 0.481 | 0/OK,0/OK | no |
| S15 | 15056 | grad | 0.996 / 1.000 | 1.000 / 1.000 | 0.752 / 0.707 | 0.771 / 0.740 | 0.475 / 0.375 | 0/OK,0/OK | no |
| S21 | 21520 | mag | 1.000 / 0.838 | 1.000 / 1.000 | 0.873 / 0.934 | 0.935 / 0.796 | 0.516 / 0.517 | 0/OK,0/OK | no |
| S21 | 21520 | grad | 1.000 / 1.000 | 1.000 / 1.000 | 0.844 / 0.766 | 0.544 / 0.425 | 0.399 / 0.394 | 0/OK,0/OK | no |
| REF40 | 39808 | mag | 1.000 / 1.000 | 1.000 / 1.000 | 0.999 / 0.957 | 0.989 / 0.884 | 0.559 / 0.588 | 0/OK,0/OK | no |

### P-2 Memoria [CALCULADO: 4·N + ceil(3·N/8) B] y tiempo de entrenamiento (suma de fases, s101 / s102)

| Red | Params | Bytes | vs 4 redes mínimas (52 928 B) | Segundos |
|---|---|---|---|---|
| S10 | 10576 | 46270 | 0.87× | 502 / 502 |
| S15 | 15056 | 65870 | 1.24× | 684 / 682 |
| S21 | 21520 | 94150 | 1.78× | 831 / 813 |
| REF40 | 39808 | 174160 | 3.29× | 1681 / 1687 |

### P-3 Gradiente frente a magnitud: diferencia de precisión media de las 4 tareas resolubles (grad − mag)

| Red | s101 | s102 |
|---|---|---|
| S10 | -0.078 | -0.002 |
| S15 | +0.007 | +0.089 |
| S21 | -0.105 | -0.094 |
