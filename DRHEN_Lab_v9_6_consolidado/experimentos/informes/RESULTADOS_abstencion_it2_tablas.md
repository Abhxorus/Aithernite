### T1. Entradas conocidas claras (vista orig; 5 tareas × 200 prompts × 3 semillas = 3000)

| router | política | cobertura (acepta) | rechazo incorrecto | precisión de ruta (entre aceptadas) | cerebro completo (abst.=0) |
|---|---|---|---|---|---|
| A_buffer | ninguna | 100.0% [100,100] |   0.0% [0,0] |  99.3% [99,100] | 0.919 |
| A_buffer | solo_dist |  99.2% [99,99] |   0.8% [1,1] |  99.6% [99,100] | 0.914 |
| A_buffer | dist+margen |  99.2% [99,99] |   0.8% [1,1] |  99.6% [99,100] | 0.913 |
| A_buffer | completa |  98.3% [98,99] |   1.7% [1,2] |  99.6% [99,100] | 0.905 |
| B_prototipos | ninguna | 100.0% [100,100] |   0.0% [0,0] | 100.0% [100,100] | 0.921 |
| B_prototipos | solo_dist |  99.1% [99,99] |   0.9% [1,1] | 100.0% [100,100] | 0.918 |
| B_prototipos | dist+margen |  97.8% [97,98] |   2.2% [2,3] | 100.0% [100,100] | 0.904 |
| B_prototipos | completa |  97.0% [96,98] |   3.0% [2,4] | 100.0% [100,100] | 0.896 |
| D_interna | ninguna | 100.0% [100,100] |   0.0% [0,0] |  87.4% [86,89] | 0.861 |
| D_interna | solo_dist |  98.5% [98,99] |   1.5% [1,2] |  87.3% [86,88] | 0.845 |
| D_interna | dist+margen |  97.6% [97,98] |   2.4% [2,3] |  87.6% [86,89] | 0.841 |
| D_interna | completa |  93.7% [93,95] |   6.3% [5,7] |  89.7% [89,91] | 0.823 |
| oráculo | - | 100% | 0% | 100% | 0.921 |
| aleatorio | - | 100% | 0% |  20.2% [19,22] | 0.295 |

### T2. Novedad: aceptación de entradas desconocidas (menor es mejor; 600 por subtipo y router)

| subtipo | A_buffer solo_dist | A_buffer dist+margen | A_buffer completa | B_prototipos solo_dist | B_prototipos dist+margen | B_prototipos completa | D_interna solo_dist | D_interna dist+margen | D_interna completa |
|---|---|---|---|---|---|---|---|---|---|
| unk_marcA_cal (familia de calibración) |  33.3% [30,37] |  33.2% [30,37] |   0.0% [0,1] |   0.0% [0,1] |   0.0% [0,1] |   0.0% [0,1] |  95.7% [94,97] |  94.7% [93,96] |   0.0% [0,1] |
| unk_marcB |  42.2% [38,46] |  42.2% [38,46] |   0.0% [0,1] |   0.0% [0,1] |   0.0% [0,1] |   0.0% [0,1] |  97.0% [95,98] |  96.3% [95,98] |   0.0% [0,1] |
| unk_ruido |  98.7% [97,99] |  98.2% [97,99] |   0.0% [0,1] |  67.5% [64,71] |  67.5% [64,71] |   0.0% [0,1] |  95.2% [93,97] |  93.3% [91,95] |   0.0% [0,1] |
| unk_token |  71.3% [68,75] |  70.2% [66,74] |   0.0% [0,1] |  94.8% [93,96] |  91.0% [88,93] |   0.0% [0,1] |  68.7% [65,72] |  67.5% [64,71] |   0.0% [0,1] |
| estr_copia28 | 100.0% [99,100] | 100.0% [99,100] |   0.0% [0,1] |  99.7% [99,100] |  99.7% [99,100] |   0.0% [0,1] |  11.0% [9,14] |  11.0% [9,14] |   0.0% [0,1] |
| estr_copia208 | 100.0% [99,100] | 100.0% [99,100] |  91.2% [89,93] | 100.0% [99,100] | 100.0% [99,100] |  91.2% [89,93] |   5.7% [4,8] |   5.7% [4,8] |   5.3% [4,7] |
| estr_assoc2 | 100.0% [99,100] | 100.0% [99,100] |  99.2% [98,100] |  95.8% [94,97] |  95.8% [94,97] |  95.0% [93,96] |  99.5% [99,100] |  96.0% [94,97] |  83.0% [80,86] |
| estr_assoc8 | 100.0% [99,100] | 100.0% [99,100] |  99.3% [98,100] |  99.0% [98,100] |  99.0% [98,100] |  98.3% [97,99] |  94.3% [92,96] |  91.8% [89,94] |  88.3% [86,91] |

Control de cobertura igualada (azar con la misma tasa de abstención que la política completa): en desconocidas acepta por construcción lo mismo que la política; el valor está en la columna 'precisión', no aquí.

### T3. Ambigüedad real: copy-48 y copia-inversa con la información del marcador perdida (|A(x)|=2)

Abstención correcta = el router no elige tarea. Elegir una de las dos acierta como mucho el 50 %.

| vista | router | solo_dist abst. | dist+margen abst. | completa abst. | completa: elige alguna de las 2 correctas | cerebro (abst.=0) completa |
|---|---|---|---|---|---|---|
| borrado | A_buffer |   0.8% [0,2] |   1.2% [1,2] | 100.0% [100,100] |   0.0% [0,0] | 0.000 |
| borrado | B_prototipos |   7.2% [6,9] |   7.2% [6,9] | 100.0% [100,100] |   0.0% [0,0] | 0.000 |
| borrado | D_interna |   0.2% [0,1] |   2.6% [2,4] | 100.0% [100,100] |   0.0% [0,0] | 0.000 |
| relleno | A_buffer |   1.0% [1,2] |   1.3% [1,2] | 100.0% [100,100] |   0.0% [0,0] | 0.000 |
| relleno | B_prototipos |   6.8% [6,8] |   6.8% [6,8] | 100.0% [100,100] |   0.0% [0,0] | 0.000 |
| relleno | D_interna |   1.6% [1,2] |   4.0% [3,5] | 100.0% [100,100] |   0.0% [0,0] | 0.000 |
| cero (cal.) | A_buffer |  66.6% [64,69] |  66.6% [64,69] | 100.0% [100,100] |   0.0% [0,0] | 0.000 |
| cero (cal.) | B_prototipos | 100.0% [100,100] | 100.0% [100,100] | 100.0% [100,100] |   0.0% [0,0] | 0.000 |
| cero (cal.) | D_interna |   0.7% [0,1] |   3.7% [3,5] | 100.0% [100,100] |   0.0% [0,0] | 0.000 |

Tareas con marcador perdido pero identificables por longitud/estructura (deben enrutarse, no abstenerse): precisión de ruta (entre aceptadas) y rechazo

| vista | router (completa) | rechazo | ruta correcta entre aceptadas |
|---|---|---|---|
| borrado | A_buffer | 100.0% [100,100] | - |
| borrado | B_prototipos | 100.0% [100,100] | - |
| borrado | D_interna | 100.0% [100,100] | - |
| relleno | A_buffer | 100.0% [100,100] | - |
| relleno | B_prototipos | 100.0% [100,100] | - |
| relleno | D_interna | 100.0% [100,100] | - |
| cero | A_buffer | 100.0% [100,100] | - |
| cero | B_prototipos | 100.0% [100,100] | - |
| cero | D_interna | 100.0% [100,100] | - |

### T4. Aliasing (vista neutra de copia-inversa = prompt válido de copy-48; NO es fallo del router)

| router | elige copy-48 | elige copia-inversa | abstiene | cerebro (abst.=0, política ninguna) |
|---|---|---|---|---|
| A_buffer | 100.0% [99,100] |   0.0% [0,1] |   0.0% [0,1] | 0.098 |
| B_prototipos | 100.0% [99,100] |   0.0% [0,1] |   0.0% [0,1] | 0.098 |
| D_interna |  75.7% [72,79] |   1.3% [1,3] |   0.0% [0,1] | 0.113 |

Aliasing estructural (prompts que SON válidos de otra tarea; no se puntúan como fallo):

| banco | router (completa) | acepta | elige recuperacion | elige copia-inversa | elige copy-48 |
|---|---|---|---|---|---|
| alias_recall | A_buffer |  97.8% [96,99] |  97.8% [96,99] |   0.0% [0,1] |   0.0% [0,1] |
| alias_recall | B_prototipos |  97.8% [96,99] |  97.8% [96,99] |   0.0% [0,1] |   0.0% [0,1] |
| alias_recall | D_interna |  97.2% [96,98] |  96.0% [94,97] |   0.0% [0,1] |   0.2% [0,1] |
| alias_reverse | A_buffer |  99.2% [98,100] |   0.0% [0,1] |  99.2% [98,100] |   0.0% [0,1] |
| alias_reverse | B_prototipos |  99.2% [98,100] |   0.0% [0,1] |  99.2% [98,100] |   0.0% [0,1] |
| alias_reverse | D_interna |  95.8% [94,97] |   1.0% [0,2] |  92.0% [90,94] |   2.0% [1,3] |

### T5. Degradación (corrupción del router; el cerebro recibe la entrada original)

Regla fijada de antemano (solo sustitución, validación): debe abstenerse si el cerebro-oráculo pierde más de la mitad de su precisión limpia.

| severidad sust. | tareas/semillas que 'deben abstenerse' | precisión limpia→corrupta del cerebro (media) |
|---|---|---|
| 10% | 0/15 | 0.88→0.78 |
| 20% | 0/15 | 0.88→0.68 |
| 40% | 1/15 | 0.88→0.51 |
| 60% | 15/15 | 0.88→0.36 |
| 80% | 15/15 | 0.88→0.22 |

| vista | router | cobertura completa | precisión de ruta entre aceptadas | cerebro (abst.=0) completa | cerebro solo_dist | oráculo |
|---|---|---|---|---|---|---|
| sust10 | A_buffer |  87.9% [87,89] |  99.7% [99,100] | 0.813 | 0.849 | 0.921 |
| sust10 | B_prototipos |  86.7% [85,88] | 100.0% [100,100] | 0.806 | 0.846 | 0.921 |
| sust10 | D_interna |  84.3% [83,86] |  89.4% [88,91] | 0.742 | 0.814 | 0.921 |
| sust20 | A_buffer |  78.9% [77,80] |  99.6% [99,100] | 0.727 | 0.785 | 0.921 |
| sust20 | B_prototipos |  77.8% [76,79] | 100.0% [100,100] | 0.721 | 0.779 | 0.921 |
| sust20 | D_interna |  75.3% [74,77] |  89.2% [88,90] | 0.662 | 0.790 | 0.921 |
| sust40 | A_buffer |  57.4% [56,59] |  99.8% [99,100] | 0.529 | 0.646 | 0.921 |
| sust40 | B_prototipos |  56.5% [55,58] | 100.0% [100,100] | 0.524 | 0.628 | 0.921 |
| sust40 | D_interna |  54.3% [53,56] |  90.2% [89,92] | 0.483 | 0.724 | 0.921 |
| sust60 | A_buffer |  39.7% [38,41] |  99.7% [99,100] | 0.360 | 0.525 | 0.921 |
| sust60 | B_prototipos |  39.1% [37,41] | 100.0% [100,100] | 0.358 | 0.496 | 0.921 |
| sust60 | D_interna |  37.8% [36,40] |  88.6% [87,90] | 0.324 | 0.674 | 0.921 |
| sust80 | A_buffer |  19.6% [18,21] | 100.0% [99,100] | 0.177 | 0.390 | 0.921 |
| sust80 | B_prototipos |  19.4% [18,21] | 100.0% [99,100] | 0.176 | 0.355 | 0.921 |
| sust80 | D_interna |  19.1% [18,21] |  90.2% [88,92] | 0.165 | 0.613 | 0.921 |
| trunc10 | A_buffer |   0.0% [0,0] | - | 0.000 | 0.266 | 0.921 |
| trunc10 | B_prototipos |   0.0% [0,0] | - | 0.000 | 0.206 | 0.921 |
| trunc10 | D_interna |   0.0% [0,0] | - | 0.000 | 0.435 | 0.921 |
| trunc30 | A_buffer |   0.0% [0,0] | - | 0.000 | 0.263 | 0.921 |
| trunc30 | B_prototipos |   0.0% [0,0] | - | 0.000 | 0.131 | 0.921 |
| trunc30 | D_interna |   0.0% [0,0] | - | 0.000 | 0.241 | 0.921 |
| trunc50 | A_buffer |   0.0% [0,0] | - | 0.000 | 0.265 | 0.921 |
| trunc50 | B_prototipos |   0.0% [0,0] | - | 0.000 | 0.023 | 0.921 |
| trunc50 | D_interna |   0.0% [0,0] | - | 0.000 | 0.023 | 0.921 |
| zero10 | A_buffer |   0.4% [0,1] |  92.3% [67,99] | 0.004 | 0.768 | 0.921 |
| zero10 | B_prototipos |   0.4% [0,1] | 100.0% [76,100] | 0.003 | 0.807 | 0.921 |
| zero10 | D_interna |   0.4% [0,1] |  84.6% [58,96] | 0.004 | 0.342 | 0.921 |
| zero30 | A_buffer |   0.0% [0,0] | - | 0.000 | 0.601 | 0.921 |
| zero30 | B_prototipos |   0.0% [0,0] | - | 0.000 | 0.115 | 0.921 |
| zero30 | D_interna |   0.0% [0,0] | - | 0.000 | 0.003 | 0.921 |
| zero50 | A_buffer |   0.0% [0,0] | - | 0.000 | 0.454 | 0.921 |
| zero50 | B_prototipos |   0.0% [0,0] | - | 0.000 | 0.000 | 0.921 |
| zero50 | D_interna |   0.0% [0,0] | - | 0.000 | 0.000 | 0.921 |

### T6. Razón de abstención (política completa; 3 semillas)

| banco | router | n | novedad | estabilidad | margen | distancia | acepta |
|---|---|---|---|---|---|---|---|
| orig | A_buffer | 3000 | 25 | 0 | 24 | 1 | 2950 |
| orig | B_prototipos | 3000 | 25 | 0 | 38 | 27 | 2910 |
| orig | D_interna | 3000 | 25 | 105 | 14 | 45 | 2811 |
| borrado | A_buffer | 1200 | 1200 | 0 | 0 | 0 | 0 |
| borrado | B_prototipos | 1200 | 1200 | 0 | 0 | 0 | 0 |
| borrado | D_interna | 1200 | 1200 | 0 | 0 | 0 | 0 |
| sust40 | A_buffer | 3000 | 1262 | 0 | 14 | 1 | 1723 |
| sust40 | B_prototipos | 3000 | 1262 | 0 | 19 | 24 | 1695 |
| sust40 | D_interna | 3000 | 1262 | 72 | 11 | 25 | 1630 |
| trunc30 | A_buffer | 3000 | 3000 | 0 | 0 | 0 | 0 |
| trunc30 | B_prototipos | 3000 | 3000 | 0 | 0 | 0 | 0 |
| trunc30 | D_interna | 3000 | 3000 | 0 | 0 | 0 | 0 |
| unk_marcA_cal | A_buffer | 600 | 600 | 0 | 0 | 0 | 0 |
| unk_marcA_cal | B_prototipos | 600 | 600 | 0 | 0 | 0 | 0 |
| unk_marcA_cal | D_interna | 600 | 600 | 0 | 0 | 0 | 0 |
| unk_marcB | A_buffer | 600 | 600 | 0 | 0 | 0 | 0 |
| unk_marcB | B_prototipos | 600 | 600 | 0 | 0 | 0 | 0 |
| unk_marcB | D_interna | 600 | 600 | 0 | 0 | 0 | 0 |
| unk_ruido | A_buffer | 600 | 600 | 0 | 0 | 0 | 0 |
| unk_ruido | B_prototipos | 600 | 600 | 0 | 0 | 0 | 0 |
| unk_ruido | D_interna | 600 | 600 | 0 | 0 | 0 | 0 |
| unk_token | A_buffer | 600 | 600 | 0 | 0 | 0 | 0 |
| unk_token | B_prototipos | 600 | 600 | 0 | 0 | 0 | 0 |
| unk_token | D_interna | 600 | 600 | 0 | 0 | 0 | 0 |
| estr_copia28 | A_buffer | 600 | 600 | 0 | 0 | 0 | 0 |
| estr_copia28 | B_prototipos | 600 | 600 | 0 | 0 | 0 | 0 |
| estr_copia28 | D_interna | 600 | 600 | 0 | 0 | 0 | 0 |
| estr_copia208 | A_buffer | 600 | 53 | 0 | 0 | 0 | 547 |
| estr_copia208 | B_prototipos | 600 | 53 | 0 | 0 | 0 | 547 |
| estr_copia208 | D_interna | 600 | 53 | 0 | 0 | 515 | 32 |
| estr_assoc2 | A_buffer | 600 | 5 | 0 | 0 | 0 | 595 |
| estr_assoc2 | B_prototipos | 600 | 5 | 0 | 0 | 25 | 570 |
| estr_assoc2 | D_interna | 600 | 5 | 87 | 8 | 2 | 498 |
| estr_assoc8 | A_buffer | 600 | 4 | 0 | 0 | 0 | 596 |
| estr_assoc8 | B_prototipos | 600 | 4 | 0 | 0 | 6 | 590 |
| estr_assoc8 | D_interna | 600 | 4 | 28 | 8 | 30 | 530 |

### T7. Ablación de señales: abstención por política (K=orig: rechazo incorrecto; UNK reservadas: abstención; AMB reservada: abstención)

| router | política | rechazo K | unk_marcB | unk_ruido | unk_token | copia28 | copia208 | assoc2 | assoc8 | AMB borrado |
|---|---|---|---|---|---|---|---|---|---|
| A_buffer | solo_dist |   0.8% [1,1] |  57.8% [54,62] |   1.3% [1,3] |  28.7% [25,32] |   0.0% [0,1] |   0.0% [0,1] |   0.0% [0,1] |   0.0% [0,1] |   0.8% [0,2] |
| A_buffer | dist+margen |   0.8% [1,1] |  57.8% [54,62] |   1.8% [1,3] |  29.8% [26,34] |   0.0% [0,1] |   0.0% [0,1] |   0.0% [0,1] |   0.0% [0,1] |   1.2% [1,2] |
| A_buffer | solo_novedad |   0.8% [1,1] | 100.0% [99,100] | 100.0% [99,100] | 100.0% [99,100] | 100.0% [99,100] |   8.8% [7,11] |   0.8% [0,2] |   0.7% [0,2] | 100.0% [100,100] |
| A_buffer | solo_estab |   0.0% [0,0] |   0.0% [0,1] |   0.2% [0,1] |   0.0% [0,1] |   0.0% [0,1] |   0.0% [0,1] |   0.0% [0,1] |   0.0% [0,1] |   0.2% [0,1] |
| A_buffer | dist+margen+nov |   1.7% [1,2] | 100.0% [99,100] | 100.0% [99,100] | 100.0% [99,100] | 100.0% [99,100] |   8.8% [7,11] |   0.8% [0,2] |   0.7% [0,2] | 100.0% [100,100] |
| A_buffer | dist+margen+estab |   0.8% [1,1] |  57.8% [54,62] |   1.8% [1,3] |  29.8% [26,34] |   0.0% [0,1] |   0.0% [0,1] |   0.0% [0,1] |   0.0% [0,1] |   1.2% [1,2] |
| A_buffer | completa |   1.7% [1,2] | 100.0% [99,100] | 100.0% [99,100] | 100.0% [99,100] | 100.0% [99,100] |   8.8% [7,11] |   0.8% [0,2] |   0.7% [0,2] | 100.0% [100,100] |
| B_prototipos | solo_dist |   0.9% [1,1] | 100.0% [99,100] |  32.5% [29,36] |   5.2% [4,7] |   0.3% [0,1] |   0.0% [0,1] |   4.2% [3,6] |   1.0% [0,2] |   7.2% [6,9] |
| B_prototipos | dist+margen |   2.2% [2,3] | 100.0% [99,100] |  32.5% [29,36] |   9.0% [7,12] |   0.3% [0,1] |   0.0% [0,1] |   4.2% [3,6] |   1.0% [0,2] |   7.2% [6,9] |
| B_prototipos | solo_novedad |   0.8% [1,1] | 100.0% [99,100] | 100.0% [99,100] | 100.0% [99,100] | 100.0% [99,100] |   8.8% [7,11] |   0.8% [0,2] |   0.7% [0,2] | 100.0% [100,100] |
| B_prototipos | solo_estab |   0.0% [0,0] |   0.0% [0,1] |   0.0% [0,1] |   0.0% [0,1] |   0.0% [0,1] |   0.0% [0,1] |   0.0% [0,1] |   0.0% [0,1] |   0.0% [0,0] |
| B_prototipos | dist+margen+nov |   3.0% [2,4] | 100.0% [99,100] | 100.0% [99,100] | 100.0% [99,100] | 100.0% [99,100] |   8.8% [7,11] |   5.0% [4,7] |   1.7% [1,3] | 100.0% [100,100] |
| B_prototipos | dist+margen+estab |   2.2% [2,3] | 100.0% [99,100] |  32.5% [29,36] |   9.0% [7,12] |   0.3% [0,1] |   0.0% [0,1] |   4.2% [3,6] |   1.0% [0,2] |   7.2% [6,9] |
| B_prototipos | completa |   3.0% [2,4] | 100.0% [99,100] | 100.0% [99,100] | 100.0% [99,100] | 100.0% [99,100] |   8.8% [7,11] |   5.0% [4,7] |   1.7% [1,3] | 100.0% [100,100] |
| D_interna | solo_dist |   1.5% [1,2] |   3.0% [2,5] |   4.8% [3,7] |  31.3% [28,35] |  89.0% [86,91] |  94.3% [92,96] |   0.5% [0,1] |   5.7% [4,8] |   0.2% [0,1] |
| D_interna | dist+margen |   2.4% [2,3] |   3.7% [2,5] |   6.7% [5,9] |  32.5% [29,36] |  89.0% [86,91] |  94.3% [92,96] |   4.0% [3,6] |   8.2% [6,11] |   2.6% [2,4] |
| D_interna | solo_novedad |   0.8% [1,1] | 100.0% [99,100] | 100.0% [99,100] | 100.0% [99,100] | 100.0% [99,100] |   8.8% [7,11] |   0.8% [0,2] |   0.7% [0,2] | 100.0% [100,100] |
| D_interna | solo_estab |   3.5% [3,4] |   5.7% [4,8] |   5.7% [4,8] |   7.8% [6,10] |   2.7% [2,4] |   0.0% [0,1] |  14.5% [12,18] |   4.8% [3,7] |   7.8% [6,9] |
| D_interna | dist+margen+nov |   3.2% [3,4] | 100.0% [99,100] | 100.0% [99,100] | 100.0% [99,100] | 100.0% [99,100] |  94.7% [93,96] |   4.8% [3,7] |   8.8% [7,11] | 100.0% [100,100] |
| D_interna | dist+margen+estab |   5.5% [5,6] |   8.8% [7,11] |  11.5% [9,14] |  37.3% [34,41] |  89.2% [86,91] |  94.3% [92,96] |  16.2% [13,19] |  11.2% [9,14] |   9.4% [8,11] |
| D_interna | completa |   6.3% [5,7] | 100.0% [99,100] | 100.0% [99,100] | 100.0% [99,100] | 100.0% [99,100] |  94.7% [93,96] |  17.0% [14,20] |  11.7% [9,14] | 100.0% [100,100] |

### T8. Control de cobertura igualada frente a la política completa (precisión de ruta entre aceptadas, K orig y sust40)

| banco | router | política completa | azar con misma cobertura |
|---|---|---|---|
| orig | A_buffer |  99.6% [99,100] |  20.1% [19,22] |
| orig | B_prototipos | 100.0% [100,100] |  20.5% [19,22] |
| orig | D_interna |  89.7% [89,91] |  20.7% [19,22] |
| sust40 | A_buffer |  99.8% [99,100] |  20.9% [19,23] |
| sust40 | B_prototipos | 100.0% [100,100] |  20.2% [18,22] |
| sust40 | D_interna |  90.2% [89,92] |  20.5% [19,23] |

### T9. Umbrales calibrados (validación), costes

| semilla | router | clave | valor |
|---|---|---|---|
| 101 | A_buffer | tau_d | 0.007465 |
| 101 | A_buffer | tau_m | 0.9863 |
| 101 | A_buffer | tau_n | 8.911 |
| 101 | A_buffer | tau_s | 0.4 |
| 101 | A_buffer | FRR_validacion_K | 0.019 |
| 101 | A_buffer | abst_validacion_familia_cal | 1 |
| 101 | B_prototipos | tau_d | -149.5 |
| 101 | B_prototipos | tau_m | 28.35 |
| 101 | B_prototipos | tau_n | 8.911 |
| 101 | B_prototipos | tau_s | 0.4 |
| 101 | B_prototipos | FRR_validacion_K | 0.027 |
| 101 | B_prototipos | abst_validacion_familia_cal | 1 |
| 101 | D_interna | tau_d | 122 |
| 101 | D_interna | tau_m | 0.398 |
| 101 | D_interna | tau_n | 8.911 |
| 101 | D_interna | tau_s | 0.4 |
| 101 | D_interna | FRR_validacion_K | 0.049 |
| 101 | D_interna | abst_validacion_familia_cal | 1 |
| 101 | - | lat_senales_superficie_us_por_prompt | 0.364 |
| 101 | - | lat_interna_D_us_por_prompt_un_forward | 1656 |
| 101 | - | perturbaciones_K | 6 |
| 101 | - | forwards_cerebro_por_prompt_D_con_estab | 7 |
| 101 | - | mem_A_bytes | 2.488e+04 |
| 101 | - | mem_B_por_tarea_bytes | 264 |
| 101 | - | mem_D_por_tarea_bytes | 512 |
| 101 | - | mem_novedad_por_tarea_bytes | 96 |
| 102 | A_buffer | tau_d | 0.6542 |
| 102 | A_buffer | tau_m | 0.07495 |
| 102 | A_buffer | tau_n | 7.793 |
| 102 | A_buffer | tau_s | 0.4 |
| 102 | A_buffer | FRR_validacion_K | 0.021 |
| 102 | A_buffer | abst_validacion_familia_cal | 1 |
| 102 | B_prototipos | tau_d | -149.3 |
| 102 | B_prototipos | tau_m | 28.59 |
| 102 | B_prototipos | tau_n | 7.793 |
| 102 | B_prototipos | tau_s | 0.4 |
| 102 | B_prototipos | FRR_validacion_K | 0.027 |
| 102 | B_prototipos | abst_validacion_familia_cal | 1 |
| 102 | D_interna | AVISO_sin_umbral_con_FRR<=5pct | 1 |
| 102 | D_interna | tau_d | 95.21 |
| 102 | D_interna | tau_m | 0.2208 |
| 102 | D_interna | tau_n | 7.793 |
| 102 | D_interna | tau_s | 0.4 |
| 102 | D_interna | FRR_validacion_K | 0.066 |
| 102 | D_interna | abst_validacion_familia_cal | -1 |
| 102 | - | lat_senales_superficie_us_por_prompt | 0.3464 |
| 102 | - | lat_interna_D_us_por_prompt_un_forward | 1700 |
| 102 | - | perturbaciones_K | 6 |
| 102 | - | forwards_cerebro_por_prompt_D_con_estab | 7 |
| 102 | - | mem_A_bytes | 2.488e+04 |
| 102 | - | mem_B_por_tarea_bytes | 264 |
| 102 | - | mem_D_por_tarea_bytes | 512 |
| 102 | - | mem_novedad_por_tarea_bytes | 96 |
| 103 | A_buffer | tau_d | 0.00744 |
| 103 | A_buffer | tau_m | 0.9858 |
| 103 | A_buffer | tau_n | 7.679 |
| 103 | A_buffer | tau_s | 0.4 |
| 103 | A_buffer | FRR_validacion_K | 0.019 |
| 103 | A_buffer | abst_validacion_familia_cal | 1 |
| 103 | B_prototipos | tau_d | -149 |
| 103 | B_prototipos | tau_m | 28.39 |
| 103 | B_prototipos | tau_n | 7.679 |
| 103 | B_prototipos | tau_s | 0.4 |
| 103 | B_prototipos | FRR_validacion_K | 0.028 |
| 103 | B_prototipos | abst_validacion_familia_cal | 1 |
| 103 | D_interna | AVISO_sin_umbral_con_FRR<=5pct | 1 |
| 103 | D_interna | tau_d | 85.59 |
| 103 | D_interna | tau_m | 0.1774 |
| 103 | D_interna | tau_n | 7.679 |
| 103 | D_interna | tau_s | 0.4 |
| 103 | D_interna | FRR_validacion_K | 0.051 |
| 103 | D_interna | abst_validacion_familia_cal | -1 |
| 103 | - | lat_senales_superficie_us_por_prompt | 0.3998 |
| 103 | - | lat_interna_D_us_por_prompt_un_forward | 1751 |
| 103 | - | perturbaciones_K | 6 |
| 103 | - | forwards_cerebro_por_prompt_D_con_estab | 7 |
| 103 | - | mem_A_bytes | 2.488e+04 |
| 103 | - | mem_B_por_tarea_bytes | 264 |
| 103 | - | mem_D_por_tarea_bytes | 512 |
| 103 | - | mem_novedad_por_tarea_bytes | 96 |