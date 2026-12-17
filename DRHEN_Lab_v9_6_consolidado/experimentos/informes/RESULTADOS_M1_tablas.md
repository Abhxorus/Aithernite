### M1-1. Reconstrucción y exactitud (cerebro real, 3 semillas × 5 tareas)

| disposición | configuraciones bit-exactas | precisión = referencia (15 pares) | reconstrucción desde cero, mediana de medianas (µs) |
|---|---|---|---|
| A_packnet | 15/15 | 15/15 | 89.1 |
| B_completas | 15/15 | 15/15 | 3.0 |
| C_diferencial | 15/15 | 15/15 | 12.8 |
| D_dispersa_ref | 15/15 | 15/15 | 129.7 |

Precisión por tarea (idéntica en las 4 disposiciones): copy-48 1.000; copy-128 1.000; copia-inversa 0.905; asociacion 0.556; recuperacion 0.963; media 0.885

### M1-2. Memoria (bytes, por semilla; idéntica en las 3)

| disposición | RAM de la estructura | disco (archivos escritos) | relativo a B |
|---|---|---|---|
| A_packnet | 318,464 | 318,464 | 0.40× |
| B_completas | 796,160 | 796,160 | 1.00× |
| C_diferencial | 318,464 | 318,464 | 0.40× |
| D_dispersa_ref | 174,161 | 174,161 | 0.22× |

### M1-3. SWITCH entre configuraciones (2000 cambios aleatorios; tiempo medio por cambio, elementos escritos)

| disposición | tiempo medio (µs), 3 semillas | rango | elementos escritos por cambio |
|---|---|---|---|
| A_packnet | 123.6 | 112.7–144.3 | 9274 |
| B_completas | 2.8 | 2.8–2.9 | 31787 |
| C_diferencial | 5.3 | 4.7–6.3 | 9274 |
| D_dispersa_ref | 193.1 | 178.6–215.3 | 9274 |

### M1-4. Capacidad tras cada tarea (semilla 101; idéntica en las 3)

| tras la tarea | parámetros propios | acumulados podables | podables sin asignar | siempre activos |
|---|---|---|---|---|
| copy-48 | 10476 | 10476 | 24372 | 4960 |
| copy-128 | 7320 | 17796 | 17052 | 4960 |
| copia-inversa | 5130 | 22926 | 11922 | 4960 |
| asociacion | 3588 | 26514 | 8334 | 4960 |
| recuperacion | 8334 | 34848 | 0 | 4960 |

### M1-5. Fallo: ruido relativo del 5 % en los pesos de un solo grupo, evaluando las 5 configuraciones (precisión; 3 semillas)

| ruido en pesos de | nº de configuraciones que lo leen | copy-48 | copy-128 | copia-inversa | asociacion | recuperacion |
|---|---|---|---|---|---|---|
| ninguno | 0 | 1.000 | 1.000 | 0.905 | 0.556 | 0.963 |
| siempre_activos | 5 | 0.999 | 1.000 | 0.870 | 0.543 | 0.956 |
| copy-48 | 5 | 0.354 | 0.487 | 0.214 | 0.218 | 0.187 |
| copy-128 | 4 | 1.000 | 1.000 | 0.890 | 0.560 | 0.959 |
| copia-inversa | 3 | 1.000 | 1.000 | 0.888 | 0.557 | 0.962 |
| asociacion | 2 | 1.000 | 1.000 | 0.905 | 0.559 | 0.958 |
| recuperacion | 1 | 1.000 | 1.000 | 0.905 | 0.556 | 0.962 |