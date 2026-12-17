### M-1 Precisión final por tarea, tamaño y semilla (101 / 102)

| Tarea | A_d8_L2_w8 (1608 p.) | B_d16_L2_w16 (5008 p.) | C_d16_L4_w16 (9488 p.) | D_d32_L2_w16 (13248 p.) | E_d32_L6_w16 (37632 p.) |
|---|---|---|---|---|---|
| copy-48 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | — |
| copy-128 | 1.000 / 0.999 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | — |
| copia-inversa | 0.586 / 0.309 | 1.000 / 0.993 | 1.000 / 1.000 | 0.998 / 1.000 | — |
| asociacion | 0.367 / 0.349 | 0.412 / 0.600 | 0.540 / 0.604 | 0.583 / 0.611 | 0.605 / 0.594 |
| recuperacion | 0.999 / 0.438 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | — |

### M-2 Pasos hasta 90 % (101 / 102; −1 = no llega)

| Tarea | A_d8_L2_w8 | B_d16_L2_w16 | C_d16_L4_w16 | D_d32_L2_w16 | E_d32_L6_w16 |
|---|---|---|---|---|---|
| copy-48 | 400 / 1100 | 300 / 400 | 300 / 300 | 300 / 300 | — |
| copy-128 | 1200 / 1500 | 500 / 700 | 400 / 400 | 300 / 400 | — |
| copia-inversa | -1 / -1 | 1200 / 1600 | 1200 / 1200 | 1100 / 1100 | — |
| asociacion | -1 / -1 | -1 / -1 | -1 / -1 | -1 / -1 | -1 / -1 |
| recuperacion | 2100 / -1 | 1900 / 700 | 700 / 1100 | 400 / 700 | — |

### M-3 Red más pequeña por tarea — criterio declarado: ≥0,95 en ambas semillas

| Tarea | Config mínima | Parámetros | Bytes (float32) |
|---|---|---|---|
| copy-48 | A_d8_L2_w8 | 1608 | 6432 |
| copy-128 | A_d8_L2_w8 | 1608 | 6432 |
| copia-inversa | B_d16_L2_w16 | 5008 | 20032 |
| asociacion | ninguna alcanza | — | — |
| recuperacion | B_d16_L2_w16 | 5008 | 20032 |

Suma de las redes mínimas por tarea (solo tareas resueltas): 13232 parámetros = 52928 B. PackNet30: 39 808 parámetros = 159 232 B (media 0,885). Cinco redes de 39 808: 796 160 B.

### M-3 Red más pequeña por tarea — secundario: ≥0,885 (media de PackNet30) en ambas semillas

| Tarea | Config mínima | Parámetros | Bytes (float32) |
|---|---|---|---|
| copy-48 | A_d8_L2_w8 | 1608 | 6432 |
| copy-128 | A_d8_L2_w8 | 1608 | 6432 |
| copia-inversa | B_d16_L2_w16 | 5008 | 20032 |
| asociacion | ninguna alcanza | — | — |
| recuperacion | B_d16_L2_w16 | 5008 | 20032 |

Suma de las redes mínimas por tarea (solo tareas resueltas): 13232 parámetros = 52928 B. PackNet30: 39 808 parámetros = 159 232 B (media 0,885). Cinco redes de 39 808: 796 160 B.
