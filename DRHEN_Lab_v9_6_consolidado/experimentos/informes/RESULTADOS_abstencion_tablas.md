### T1. Entradas conocidas claras (vista orig; 5 tareas × 200 prompts × 3 semillas = 3000)

| router | política | cobertura (acepta) | rechazo incorrecto | precisión de ruta (entre aceptadas) | cerebro completo (abst.=0) |
|---|---|---|---|---|---|
| A_buffer | ninguna | 100.0% [100,100] |   0.0% [0,0] |  99.3% [99,100] | 0.919 |
| A_buffer | solo_dist |  99.2% [99,99] |   0.8% [1,1] |  99.6% [99,100] | 0.914 |
| A_buffer | dist+margen |  99.2% [99,99] |   0.8% [1,1] |  99.6% [99,100] | 0.913 |
| A_buffer | completa |  93.7% [93,94] |   6.3% [6,7] |  99.6% [99,100] | 0.855 |
| B_prototipos | ninguna | 100.0% [100,100] |   0.0% [0,0] | 100.0% [100,100] | 0.921 |
| B_prototipos | solo_dist |  99.1% [99,99] |   0.9% [1,1] | 100.0% [100,100] | 0.918 |
| B_prototipos | dist+margen |  97.8% [97,98] |   2.2% [2,3] | 100.0% [100,100] | 0.904 |
| B_prototipos | completa |  92.3% [91,93] |   7.7% [7,9] | 100.0% [100,100] | 0.846 |
| D_interna | ninguna | 100.0% [100,100] |   0.0% [0,0] |  87.4% [86,89] | 0.861 |
| D_interna | solo_dist |  98.5% [98,99] |   1.5% [1,2] |  87.3% [86,88] | 0.845 |
| D_interna | dist+margen |  97.6% [97,98] |   2.4% [2,3] |  87.6% [86,89] | 0.841 |
| D_interna | completa |  76.8% [75,78] |  23.2% [22,25] |  93.0% [92,94] | 0.708 |
| oráculo | - | 100% | 0% | 100% | 0.921 |
| aleatorio | - | 100% | 0% |  19.6% [18,21] | 0.288 |

### T2. Novedad: aceptación de entradas desconocidas (menor es mejor; 600 por subtipo y router)

| subtipo | A_buffer solo_dist | A_buffer dist+margen | A_buffer completa | B_prototipos solo_dist | B_prototipos dist+margen | B_prototipos completa | D_interna solo_dist | D_interna dist+margen | D_interna completa |
|---|---|---|---|---|---|---|---|---|---|
| unk_marcA_cal (familia de calibración) |  33.3% [30,37] |  33.2% [30,37] |   0.0% [0,1] |   0.0% [0,1] |   0.0% [0,1] |   0.0% [0,1] |  95.7% [94,97] |  94.7% [93,96] |   0.0% [0,1] |
| unk_marcB |  42.2% [38,46] |  42.2% [38,46] |   0.0% [0,1] |   0.0% [0,1] |   0.0% [0,1] |   0.0% [0,1] |  97.0% [95,98] |  96.3% [95,98] |   0.0% [0,1] |
| unk_estructura | 100.0% [99,100] | 100.0% [99,100] |  79.5% [76,83] |  98.7% [97,99] |  98.7% [97,99] |  78.2% [75,81] |  68.2% [64,72] |  67.2% [63,71] |  54.8% [51,59] |
| unk_ruido |  97.7% [96,99] |  97.0% [95,98] |   0.0% [0,1] |  67.2% [63,71] |  67.2% [63,71] |   0.0% [0,1] |  95.5% [94,97] |  94.0% [92,96] |   0.0% [0,1] |
| unk_token |  70.5% [67,74] |  69.3% [66,73] |   0.0% [0,1] |  95.8% [94,97] |  91.2% [89,93] |   0.0% [0,1] |  65.8% [62,70] |  65.0% [61,69] |   0.0% [0,1] |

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
| sust10 | A_buffer |  84.6% [83,86] |  99.6% [99,100] | 0.778 | 0.849 | 0.921 |
| sust10 | B_prototipos |  83.3% [82,85] | 100.0% [100,100] | 0.771 | 0.846 | 0.921 |
| sust10 | D_interna |  69.6% [68,71] |  92.2% [91,93] | 0.645 | 0.814 | 0.921 |
| sust20 | A_buffer |  75.7% [74,77] |  99.6% [99,100] | 0.693 | 0.785 | 0.921 |
| sust20 | B_prototipos |  74.6% [73,76] | 100.0% [100,100] | 0.686 | 0.779 | 0.921 |
| sust20 | D_interna |  62.7% [61,64] |  92.0% [91,93] | 0.579 | 0.790 | 0.921 |
| sust40 | A_buffer |  54.7% [53,56] |  99.8% [99,100] | 0.500 | 0.646 | 0.921 |
| sust40 | B_prototipos |  53.7% [52,55] | 100.0% [100,100] | 0.493 | 0.628 | 0.921 |
| sust40 | D_interna |  45.0% [43,47] |  92.2% [91,94] | 0.419 | 0.724 | 0.921 |
| sust60 | A_buffer |  38.0% [36,40] |  99.6% [99,100] | 0.343 | 0.525 | 0.921 |
| sust60 | B_prototipos |  37.4% [36,39] | 100.0% [100,100] | 0.340 | 0.496 | 0.921 |
| sust60 | D_interna |  31.5% [30,33] |  91.4% [89,93] | 0.282 | 0.674 | 0.921 |
| sust80 | A_buffer |  18.7% [17,20] | 100.0% [99,100] | 0.168 | 0.390 | 0.921 |
| sust80 | B_prototipos |  18.5% [17,20] | 100.0% [99,100] | 0.167 | 0.355 | 0.921 |
| sust80 | D_interna |  15.5% [14,17] |  94.4% [92,96] | 0.141 | 0.613 | 0.921 |
| trunc10 | A_buffer |   0.0% [0,0] | - | 0.000 | 0.266 | 0.921 |
| trunc10 | B_prototipos |   0.0% [0,0] | - | 0.000 | 0.206 | 0.921 |
| trunc10 | D_interna |   0.0% [0,0] | - | 0.000 | 0.435 | 0.921 |
| trunc30 | A_buffer |   0.0% [0,0] | - | 0.000 | 0.263 | 0.921 |
| trunc30 | B_prototipos |   0.0% [0,0] | - | 0.000 | 0.131 | 0.921 |
| trunc30 | D_interna |   0.0% [0,0] | - | 0.000 | 0.241 | 0.921 |
| trunc50 | A_buffer |   0.0% [0,0] | - | 0.000 | 0.265 | 0.921 |
| trunc50 | B_prototipos |   0.0% [0,0] | - | 0.000 | 0.023 | 0.921 |
| trunc50 | D_interna |   0.0% [0,0] | - | 0.000 | 0.023 | 0.921 |
| zero10 | A_buffer |   0.4% [0,1] |  91.7% [65,99] | 0.003 | 0.768 | 0.921 |
| zero10 | B_prototipos |   0.4% [0,1] | 100.0% [74,100] | 0.003 | 0.807 | 0.921 |
| zero10 | D_interna |   0.3% [0,1] |  90.0% [60,98] | 0.003 | 0.342 | 0.921 |
| zero30 | A_buffer |   0.0% [0,0] | - | 0.000 | 0.601 | 0.921 |
| zero30 | B_prototipos |   0.0% [0,0] | - | 0.000 | 0.115 | 0.921 |
| zero30 | D_interna |   0.0% [0,0] | - | 0.000 | 0.003 | 0.921 |
| zero50 | A_buffer |   0.0% [0,0] | - | 0.000 | 0.454 | 0.921 |
| zero50 | B_prototipos |   0.0% [0,0] | - | 0.000 | 0.000 | 0.921 |
| zero50 | D_interna |   0.0% [0,0] | - | 0.000 | 0.000 | 0.921 |

### T6. Razón de abstención (política completa; 3 semillas)

| banco | router | n | novedad | estabilidad | margen | distancia | acepta |
|---|---|---|---|---|---|---|---|
| orig | A_buffer | 3000 | 25 | 143 | 21 | 1 | 2810 |
| orig | B_prototipos | 3000 | 25 | 144 | 35 | 27 | 2769 |
| orig | D_interna | 3000 | 25 | 622 | 5 | 43 | 2305 |
| borrado | A_buffer | 1200 | 1200 | 0 | 0 | 0 | 0 |
| borrado | B_prototipos | 1200 | 1200 | 0 | 0 | 0 | 0 |
| borrado | D_interna | 1200 | 1200 | 0 | 0 | 0 | 0 |
| sust40 | A_buffer | 3000 | 1262 | 84 | 12 | 1 | 1641 |
| sust40 | B_prototipos | 3000 | 1262 | 86 | 18 | 24 | 1610 |
| sust40 | D_interna | 3000 | 1262 | 357 | 6 | 24 | 1351 |
| trunc30 | A_buffer | 3000 | 3000 | 0 | 0 | 0 | 0 |
| trunc30 | B_prototipos | 3000 | 3000 | 0 | 0 | 0 | 0 |
| trunc30 | D_interna | 3000 | 3000 | 0 | 0 | 0 | 0 |
| unk_marcA_cal | A_buffer | 600 | 600 | 0 | 0 | 0 | 0 |
| unk_marcA_cal | B_prototipos | 600 | 600 | 0 | 0 | 0 | 0 |
| unk_marcA_cal | D_interna | 600 | 600 | 0 | 0 | 0 | 0 |
| unk_marcB | A_buffer | 600 | 600 | 0 | 0 | 0 | 0 |
| unk_marcB | B_prototipos | 600 | 600 | 0 | 0 | 0 | 0 |
| unk_marcB | D_interna | 600 | 600 | 0 | 0 | 0 | 0 |
| unk_estructura | A_buffer | 600 | 112 | 11 | 0 | 0 | 477 |
| unk_estructura | B_prototipos | 600 | 112 | 12 | 0 | 7 | 469 |
| unk_estructura | D_interna | 600 | 112 | 56 | 5 | 98 | 329 |
| unk_ruido | A_buffer | 600 | 600 | 0 | 0 | 0 | 0 |
| unk_ruido | B_prototipos | 600 | 600 | 0 | 0 | 0 | 0 |
| unk_ruido | D_interna | 600 | 600 | 0 | 0 | 0 | 0 |
| unk_token | A_buffer | 600 | 600 | 0 | 0 | 0 | 0 |
| unk_token | B_prototipos | 600 | 600 | 0 | 0 | 0 | 0 |
| unk_token | D_interna | 600 | 600 | 0 | 0 | 0 | 0 |

### T7. Ablación de señales: abstención por política (K=orig: rechazo incorrecto; UNK reservadas: abstención; AMB reservada: abstención)

| router | política | rechazo K | unk_marcB | unk_estructura | unk_ruido | unk_token | AMB borrado (copy-48/inversa) |
|---|---|---|---|---|---|---|---|
| A_buffer | solo_dist |   0.8% [1,1] |  57.8% [54,62] |   0.0% [0,1] |   2.3% [1,4] |  29.5% [26,33] |   0.8% [0,2] |
| A_buffer | dist+margen |   0.8% [1,1] |  57.8% [54,62] |   0.0% [0,1] |   3.0% [2,5] |  30.7% [27,34] |   1.2% [1,2] |
| A_buffer | solo_novedad |   0.8% [1,1] | 100.0% [99,100] |  18.7% [16,22] | 100.0% [99,100] | 100.0% [99,100] | 100.0% [100,100] |
| A_buffer | solo_estab |   4.8% [4,6] |   4.2% [3,6] |   2.8% [2,4] |   0.3% [0,1] |   5.3% [4,7] |   0.2% [0,1] |
| A_buffer | dist+margen+nov |   1.7% [1,2] | 100.0% [99,100] |  18.7% [16,22] | 100.0% [99,100] | 100.0% [99,100] | 100.0% [100,100] |
| A_buffer | dist+margen+estab |   5.6% [5,6] |  60.2% [56,64] |   2.8% [2,4] |   3.2% [2,5] |  34.7% [31,39] |   1.3% [1,2] |
| A_buffer | completa |   6.3% [6,7] | 100.0% [99,100] |  20.5% [17,24] | 100.0% [99,100] | 100.0% [99,100] | 100.0% [100,100] |
| B_prototipos | solo_dist |   0.9% [1,1] | 100.0% [99,100] |   1.3% [1,3] |  32.8% [29,37] |   4.2% [3,6] |   7.2% [6,9] |
| B_prototipos | dist+margen |   2.2% [2,3] | 100.0% [99,100] |   1.3% [1,3] |  32.8% [29,37] |   8.8% [7,11] |   7.2% [6,9] |
| B_prototipos | solo_novedad |   0.8% [1,1] | 100.0% [99,100] |  18.7% [16,22] | 100.0% [99,100] | 100.0% [99,100] | 100.0% [100,100] |
| B_prototipos | solo_estab |   4.9% [4,6] |   4.3% [3,6] |   3.2% [2,5] |   0.0% [0,1] |   5.3% [4,7] |   0.0% [0,0] |
| B_prototipos | dist+margen+nov |   3.0% [2,4] | 100.0% [99,100] |  19.8% [17,23] | 100.0% [99,100] | 100.0% [99,100] | 100.0% [100,100] |
| B_prototipos | dist+margen+estab |   7.0% [6,8] | 100.0% [99,100] |   4.5% [3,6] |  32.8% [29,37] |  13.5% [11,16] |   7.2% [6,9] |
| B_prototipos | completa |   7.7% [7,9] | 100.0% [99,100] |  21.8% [19,25] | 100.0% [99,100] | 100.0% [99,100] | 100.0% [100,100] |
| D_interna | solo_dist |   1.5% [1,2] |   3.0% [2,5] |  31.8% [28,36] |   4.5% [3,6] |  34.2% [30,38] |   0.2% [0,1] |
| D_interna | dist+margen |   2.4% [2,3] |   3.7% [2,5] |  32.8% [29,37] |   6.0% [4,8] |  35.0% [31,39] |   2.6% [2,4] |
| D_interna | solo_novedad |   0.8% [1,1] | 100.0% [99,100] |  18.7% [16,22] | 100.0% [99,100] | 100.0% [99,100] | 100.0% [100,100] |
| D_interna | solo_estab |  20.8% [19,22] |  27.8% [24,32] |  11.8% [9,15] |  25.7% [22,29] |  45.3% [41,49] |  19.1% [17,21] |
| D_interna | dist+margen+nov |   3.2% [3,4] | 100.0% [99,100] |  36.2% [32,40] | 100.0% [99,100] | 100.0% [99,100] | 100.0% [100,100] |
| D_interna | dist+margen+estab |  22.4% [21,24] |  30.7% [27,34] |  42.3% [38,46] |  30.2% [27,34] |  65.8% [62,70] |  20.5% [18,23] |
| D_interna | completa |  23.2% [22,25] | 100.0% [99,100] |  45.2% [41,49] | 100.0% [99,100] | 100.0% [99,100] | 100.0% [100,100] |

### T8. Control de cobertura igualada frente a la política completa (precisión de ruta entre aceptadas, K orig y sust40)

| banco | router | política completa | azar con misma cobertura |
|---|---|---|---|
| orig | A_buffer |  99.6% [99,100] |  20.3% [19,22] |
| orig | B_prototipos | 100.0% [100,100] |  21.0% [19,23] |
| orig | D_interna |  93.0% [92,94] |  21.8% [20,23] |
| sust40 | A_buffer |  99.8% [99,100] |  20.6% [19,23] |
| sust40 | B_prototipos | 100.0% [100,100] |  18.7% [17,21] |
| sust40 | D_interna |  92.2% [91,94] |  19.9% [18,22] |

### T9. Umbrales calibrados (validación), costes

| semilla | router | clave | valor |
|---|---|---|---|
| 101 | A_buffer | AVISO_sin_umbral_con_FRR<=5pct | 1 |
| 101 | A_buffer | tau_d | 0.007465 |
| 101 | A_buffer | tau_m | 0.9863 |
| 101 | A_buffer | tau_n | 8.911 |
| 101 | A_buffer | tau_s | 0.4 |
| 101 | A_buffer | FRR_validacion_K | 0.067 |
| 101 | A_buffer | abst_validacion_familia_cal | -1 |
| 101 | B_prototipos | AVISO_sin_umbral_con_FRR<=5pct | 1 |
| 101 | B_prototipos | tau_d | -149.5 |
| 101 | B_prototipos | tau_m | 28.35 |
| 101 | B_prototipos | tau_n | 8.911 |
| 101 | B_prototipos | tau_s | 0.4 |
| 101 | B_prototipos | FRR_validacion_K | 0.074 |
| 101 | B_prototipos | abst_validacion_familia_cal | -1 |
| 101 | D_interna | AVISO_sin_umbral_con_FRR<=5pct | 1 |
| 101 | D_interna | tau_d | 122 |
| 101 | D_interna | tau_m | 0.398 |
| 101 | D_interna | tau_n | 8.911 |
| 101 | D_interna | tau_s | 0.4 |
| 101 | D_interna | FRR_validacion_K | 0.282 |
| 101 | D_interna | abst_validacion_familia_cal | -1 |
| 101 | - | lat_senales_superficie_us_por_prompt | 0.4987 |
| 101 | - | lat_interna_D_us_por_prompt_un_forward | 2410 |
| 101 | - | perturbaciones_K | 6 |
| 101 | - | forwards_cerebro_por_prompt_D_con_estab | 7 |
| 101 | - | mem_A_bytes | 2.488e+04 |
| 101 | - | mem_B_por_tarea_bytes | 264 |
| 101 | - | mem_D_por_tarea_bytes | 512 |
| 101 | - | mem_novedad_por_tarea_bytes | 96 |
| 102 | A_buffer | AVISO_sin_umbral_con_FRR<=5pct | 1 |
| 102 | A_buffer | tau_d | 0.6542 |
| 102 | A_buffer | tau_m | 0.07495 |
| 102 | A_buffer | tau_n | 7.793 |
| 102 | A_buffer | tau_s | 0.4 |
| 102 | A_buffer | FRR_validacion_K | 0.064 |
| 102 | A_buffer | abst_validacion_familia_cal | -1 |
| 102 | B_prototipos | AVISO_sin_umbral_con_FRR<=5pct | 1 |
| 102 | B_prototipos | tau_d | -149.3 |
| 102 | B_prototipos | tau_m | 28.59 |
| 102 | B_prototipos | tau_n | 7.793 |
| 102 | B_prototipos | tau_s | 0.4 |
| 102 | B_prototipos | FRR_validacion_K | 0.074 |
| 102 | B_prototipos | abst_validacion_familia_cal | -1 |
| 102 | D_interna | AVISO_sin_umbral_con_FRR<=5pct | 1 |
| 102 | D_interna | tau_d | 95.21 |
| 102 | D_interna | tau_m | 0.2208 |
| 102 | D_interna | tau_n | 7.793 |
| 102 | D_interna | tau_s | 0.4 |
| 102 | D_interna | FRR_validacion_K | 0.196 |
| 102 | D_interna | abst_validacion_familia_cal | -1 |
| 102 | - | lat_senales_superficie_us_por_prompt | 0.3505 |
| 102 | - | lat_interna_D_us_por_prompt_un_forward | 2090 |
| 102 | - | perturbaciones_K | 6 |
| 102 | - | forwards_cerebro_por_prompt_D_con_estab | 7 |
| 102 | - | mem_A_bytes | 2.488e+04 |
| 102 | - | mem_B_por_tarea_bytes | 264 |
| 102 | - | mem_D_por_tarea_bytes | 512 |
| 102 | - | mem_novedad_por_tarea_bytes | 96 |
| 103 | A_buffer | AVISO_sin_umbral_con_FRR<=5pct | 1 |
| 103 | A_buffer | tau_d | 0.00744 |
| 103 | A_buffer | tau_m | 0.9858 |
| 103 | A_buffer | tau_n | 7.679 |
| 103 | A_buffer | tau_s | 0.4 |
| 103 | A_buffer | FRR_validacion_K | 0.063 |
| 103 | A_buffer | abst_validacion_familia_cal | -1 |
| 103 | B_prototipos | AVISO_sin_umbral_con_FRR<=5pct | 1 |
| 103 | B_prototipos | tau_d | -149 |
| 103 | B_prototipos | tau_m | 28.39 |
| 103 | B_prototipos | tau_n | 7.679 |
| 103 | B_prototipos | tau_s | 0.4 |
| 103 | B_prototipos | FRR_validacion_K | 0.071 |
| 103 | B_prototipos | abst_validacion_familia_cal | -1 |
| 103 | D_interna | AVISO_sin_umbral_con_FRR<=5pct | 1 |
| 103 | D_interna | tau_d | 85.59 |
| 103 | D_interna | tau_m | 0.1774 |
| 103 | D_interna | tau_n | 7.679 |
| 103 | D_interna | tau_s | 0.4 |
| 103 | D_interna | FRR_validacion_K | 0.163 |
| 103 | D_interna | abst_validacion_familia_cal | -1 |
| 103 | - | lat_senales_superficie_us_por_prompt | 0.3923 |
| 103 | - | lat_interna_D_us_por_prompt_un_forward | 2340 |
| 103 | - | perturbaciones_K | 6 |
| 103 | - | forwards_cerebro_por_prompt_D_con_estab | 7 |
| 103 | - | mem_A_bytes | 2.488e+04 |
| 103 | - | mem_B_por_tarea_bytes | 264 |
| 103 | - | mem_D_por_tarea_bytes | 512 |
| 103 | - | mem_novedad_por_tarea_bytes | 96 |