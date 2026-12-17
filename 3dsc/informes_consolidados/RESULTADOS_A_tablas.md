### A-1. Resultados por semilla (precisión por símbolo, 200 secuencias por evaluación)

| semilla | método | T1 tras aprender T2 | T2 | parámetros que pueden cambiar en T2 | parámetros exclusivos de la 2.ª configuración | tiempo de entrenamiento T2 (s) |
|---|---|---|---|---|---|---|
| 101 | Z0 (solo T1) | 1.000 | 0.164 (cabeza 0) | – | – | – |
| 101 | M1 entrenamiento convencional (cabezas por tarea) (datos previos) | 0.079 | 1.000 | 39,808 | 39 808 (todos) | 260 |
| 101 | M1b convencional (cabeza única) (datos previos) | 0.248 | 1.000 | 37,632 | 37 632 (todos) | 287 |
| 101 | M2 PackNet30 (datos previos) | 1.000 | 1.000 | 24,916 | 7 320 pesos + cabeza | 313 |
| 101 | M3 derivación 3DSC: cabeza | 1.000 | 0.429 | K=0 | 544 | 611 |
| 101 | M3 derivación 3DSC: grad | 0.437 | 1.000 | K=7320 | 7,864 | 636 |
| 101 | M3 derivación 3DSC: mag | 0.701 | 1.000 | K=7344 | 7,888 | 636 |
| 101 | M3 derivación 3DSC: rand | 0.568 | 1.000 | K=7344 | 7,888 | 640 |
| 101 | M3 derivación 3DSC: anti | 0.527 | 1.000 | K=7320 | 7,864 | 632 |
| 101 | M3 derivación 3DSC: full | 0.165 | 1.000 | K=0 | 39,520 | 626 |
| 102 | Z0 (solo T1) | 1.000 | 0.000 (cabeza 0) | – | – | – |
| 102 | M1 entrenamiento convencional (cabezas por tarea) (datos previos) | 0.142 | 1.000 | 39,808 | 39 808 (todos) | 241 |
| 102 | M1b convencional (cabeza única) (datos previos) | 0.068 | 1.000 | 37,632 | 37 632 (todos) | 256 |
| 102 | M2 PackNet30 (datos previos) | 1.000 | 1.000 | 24,916 | 7 320 pesos + cabeza | 315 |
| 102 | M3 derivación 3DSC: cabeza | 1.000 | 0.264 | K=0 | 544 | 612 |
| 102 | M3 derivación 3DSC: grad | 0.119 | 1.000 | K=7320 | 7,864 | 635 |
| 102 | M3 derivación 3DSC: mag | 0.762 | 1.000 | K=7344 | 7,888 | 629 |
| 102 | M3 derivación 3DSC: rand | 0.661 | 1.000 | K=7344 | 7,888 | 638 |
| 102 | M3 derivación 3DSC: anti | 0.428 | 1.000 | K=7320 | 7,864 | 631 |
| 102 | M3 derivación 3DSC: full | 0.305 | 1.000 | K=0 | 39,520 | 622 |

### A-2. Parámetros: modificados, compartidos y solape con PackNet30

| semilla | variante | K permitidos | realmente modificados | permitidos sin cambio | exclusivos de Z1 (difieren de Z0, incl. cabeza) | compartidos con Z0 | solape con los pesos de la tarea 2 de PackNet30 |
|---|---|---|---|---|---|---|---|
| 101 | cabeza | 0 | 0 | 0 | 544 | 39,264 | – |
| 101 | grad | 7320 | 7320 | 0 | 7,864 | 31,944 | 0.200 |
| 101 | mag | 7344 | 7344 | 0 | 7,888 | 31,920 | 0.030 |
| 101 | rand | 7344 | 7344 | 0 | 7,888 | 31,920 | 0.216 |
| 101 | anti | 7320 | 7320 | 0 | 7,864 | 31,944 | 0.217 |
| 101 | full | 0 | 0 | 0 | 39,520 | 288 | – |
| 102 | cabeza | 0 | 0 | 0 | 544 | 39,264 | – |
| 102 | grad | 7320 | 7320 | 0 | 7,864 | 31,944 | 0.196 |
| 102 | mag | 7344 | 7344 | 0 | 7,888 | 31,920 | 0.064 |
| 102 | rand | 7344 | 7344 | 0 | 7,888 | 31,920 | 0.220 |
| 102 | anti | 7320 | 7320 | 0 | 7,864 | 31,944 | 0.213 |
| 102 | full | 0 | 0 | 0 | 39,520 | 288 | – |

### A-3. Costes

| semilla | variante | RAM/disco Z0 (B) | bytes exclusivos de Z1 (idx+valor) | copia completa (B) | reconstruir Z1 desde Z0 (µs) | cambiar Z0↔Z1 (µs) |
|---|---|---|---|---|---|---|
| 101 | cabeza | 159,232 | 4,352 | 159,232 | 3.5 | 0.2 |
| 101 | grad | 159,232 | 62,912 | 159,232 | 7.1 | 3.7 |
| 101 | mag | 159,232 | 63,104 | 159,232 | 7.2 | 4.1 |
| 101 | rand | 159,232 | 63,104 | 159,232 | 7.1 | 3.9 |
| 101 | anti | 159,232 | 62,912 | 159,232 | 7.3 | 3.4 |
| 101 | full | 159,232 | 316,160 | 159,232 | 18.8 | 14.9 |
| 102 | cabeza | 159,232 | 4,352 | 159,232 | 3.4 | 0.2 |
| 102 | grad | 159,232 | 62,912 | 159,232 | 5.8 | 3.0 |
| 102 | mag | 159,232 | 63,104 | 159,232 | 7.5 | 4.0 |
| 102 | rand | 159,232 | 63,104 | 159,232 | 7.5 | 3.8 |
| 102 | anti | 159,232 | 62,912 | 159,232 | 7.8 | 3.7 |
| 102 | full | 159,232 | 316,160 | 159,232 | 14.6 | 12.0 |

### A-4. Pruebas de integridad (1 = superada)

| semilla | variante | hash de Z0 intacto | parámetros no permitidos = Z0 (bit a bit) | Z0 reevaluada igual tras entrenar Z1 | Z1 reconstruida desde disco bit a bit | resultados iguales tras recargar | aislamiento (sin referencias compartidas) |
|---|---|---|---|---|---|---|---|
| 101 | cabeza | 1 | 1 | 1 | 1 | 1 | 1 |
| 101 | grad | 1 | 1 | 1 | 1 | 1 | 1 |
| 101 | mag | 1 | 1 | 1 | 1 | 1 | 1 |
| 101 | rand | 1 | 1 | 1 | 1 | 1 | 1 |
| 101 | anti | 1 | 1 | 1 | 1 | 1 | 1 |
| 101 | full | 1 | 1 | 1 | 1 | 1 | 1 |
| 102 | cabeza | 1 | 1 | 1 | 1 | 1 | 1 |
| 102 | grad | 1 | 1 | 1 | 1 | 1 | 1 |
| 102 | mag | 1 | 1 | 1 | 1 | 1 | 1 |
| 102 | rand | 1 | 1 | 1 | 1 | 1 | 1 |
| 102 | anti | 1 | 1 | 1 | 1 | 1 | 1 |
| 102 | full | 1 | 1 | 1 | 1 | 1 | 1 |

### A-5. Distribución por capa de los pesos permitidos (seleccionados / prunables de la capa)

| semilla | variante | capa 0 | capa 1 | capa 2 | capa 3 | capa 4 | capa 5 |
|---|---|---|---|---|---|---|---|
| 101 | anti | 978/5808 | 1723/5808 | 1361/5808 | 1508/5808 | 1305/5808 | 445/5808 |
| 101 | grad | 740/5808 | 1006/5808 | 1105/5808 | 917/5808 | 561/5808 | 2991/5808 |
| 101 | mag | 1224/5808 | 1224/5808 | 1224/5808 | 1224/5808 | 1224/5808 | 1224/5808 |
| 101 | rand | 1224/5808 | 1224/5808 | 1224/5808 | 1224/5808 | 1224/5808 | 1224/5808 |
| 102 | anti | 291/5808 | 1879/5808 | 1462/5808 | 2002/5808 | 930/5808 | 756/5808 |
| 102 | grad | 1294/5808 | 807/5808 | 745/5808 | 605/5808 | 1460/5808 | 2409/5808 |
| 102 | mag | 1224/5808 | 1224/5808 | 1224/5808 | 1224/5808 | 1224/5808 | 1224/5808 |
| 102 | rand | 1224/5808 | 1224/5808 | 1224/5808 | 1224/5808 | 1224/5808 | 1224/5808 |