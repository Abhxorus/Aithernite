# Hipótesis "pila congelada" — resultados (Hyena, 5 tareas, 3000 pasos/fase)

| Configuración | Semillas | Parámetros | Precisión final media (5 tareas) | Olvido medio (T1–T4) | Congelado verificado | Tiempo total (s) |
|---|---|---|---|---|---|---|
| ewc10000 | 1 | 37632 | 0.277 ± 0.000 | 0.725 ± 0.000 | n/a | 566 |
| ewc1000 | 3 | 37632 | 0.261 ± 0.022 | 0.784 ± 0.013 | n/a | 591 |
| ewc100 | 1 | 37632 | 0.293 ± 0.000 | 0.777 ± 0.000 | n/a | 598 |
| packnet30 | 3 | 39808 | 0.885 ± 0.017 | 0.000 ± 0.000 | OK | 710 |
| packnet50 | 1 | 39808 | 0.813 ± 0.000 | 0.000 ± 0.000 | OK | 684 |
| plain2 | 3 | 13248 | 0.301 ± 0.025 | 0.773 ± 0.033 | n/a | 207 |
| plain6_heads | 2 | 39808 | 0.269 ± 0.010 | 0.811 ± 0.021 | n/a | 581 |
| plain6 | 3 | 37632 | 0.286 ± 0.016 | 0.789 ± 0.016 | n/a | 635 |
| replay6 | 3 | 37632 | 0.888 ± 0.022 | 0.040 ± 0.033 | n/a | 596 |
| stack_copy | 3 | 39808 | 0.738 ± 0.013 | 0.000 ± 0.000 | OK | 389 |
| stack | 3 | 39808 | 0.723 ± 0.016 | 0.000 ± 0.000 | OK | 409 |

## ewc10000 (n=1)

Precisión por símbolo, media entre semillas (fila = tras la fase, columna = tarea evaluada)

| Tras fase | copy-48 | copy-128 | copia-inversa | asociacion | recuperacion |
|---|---|---|---|---|---|
| 1 (copy-48) | 1.000 | 0.100 | 0.113 | 0.286 | 0.091 |
| 2 (copy-128) | 0.175 | 1.000 | 0.168 | 0.101 | 0.067 |
| 3 (copia-inversa) | 0.076 | 0.235 | 1.000 | 0.096 | 0.099 |
| 4 (asociacion) | 0.596 | 0.063 | 0.139 | 0.698 | 0.203 |
| 5 (recuperacion) | 0.281 | 0.088 | 0.118 | 0.309 | 0.586 |

Pasos hasta 90 % (probe, rejilla 100, mediana): copy-48: 300; copy-128: 100; copia-inversa: 300; asociacion: no llega [1 sin llegar]; recuperacion: no llega [1 sin llegar]

## ewc1000 (n=3)

Precisión por símbolo, media entre semillas (fila = tras la fase, columna = tarea evaluada)

| Tras fase | copy-48 | copy-128 | copia-inversa | asociacion | recuperacion |
|---|---|---|---|---|---|
| 1 (copy-48) | 1.000 | 0.080 | 0.105 | 0.322 | 0.097 |
| 2 (copy-128) | 0.338 | 1.000 | 0.164 | 0.195 | 0.103 |
| 3 (copia-inversa) | 0.086 | 0.312 | 1.000 | 0.103 | 0.101 |
| 4 (asociacion) | 0.570 | 0.114 | 0.094 | 0.596 | 0.204 |
| 5 (recuperacion) | 0.126 | 0.112 | 0.109 | 0.112 | 0.846 |

Pasos hasta 90 % (probe, rejilla 100, mediana): copy-48: 300; copy-128: 100; copia-inversa: 600; asociacion: no llega [3 sin llegar]; recuperacion: 2000 [2 sin llegar]

## ewc100 (n=1)

Precisión por símbolo, media entre semillas (fila = tras la fase, columna = tarea evaluada)

| Tras fase | copy-48 | copy-128 | copia-inversa | asociacion | recuperacion |
|---|---|---|---|---|---|
| 1 (copy-48) | 1.000 | 0.100 | 0.113 | 0.286 | 0.091 |
| 2 (copy-128) | 0.137 | 1.000 | 0.162 | 0.106 | 0.092 |
| 3 (copia-inversa) | 0.116 | 0.269 | 1.000 | 0.096 | 0.086 |
| 4 (asociacion) | 0.517 | 0.099 | 0.111 | 0.575 | 0.223 |
| 5 (recuperacion) | 0.134 | 0.095 | 0.126 | 0.114 | 0.996 |

Pasos hasta 90 % (probe, rejilla 100, mediana): copy-48: 300; copy-128: 100; copia-inversa: 200; asociacion: no llega [1 sin llegar]; recuperacion: 500

## packnet30 (n=3)

Precisión por símbolo, media entre semillas (fila = tras la fase, columna = tarea evaluada)

| Tras fase | copy-48 | copy-128 | copia-inversa | asociacion | recuperacion |
|---|---|---|---|---|---|
| 1 (copy-48) | 1.000 | 0.063 | 0.057 | 0.055 | 0.066 |
| 2 (copy-128) | 1.000 | 1.000 | 0.066 | 0.055 | 0.048 |
| 3 (copia-inversa) | 1.000 | 1.000 | 0.898 | 0.060 | 0.046 |
| 4 (asociacion) | 1.000 | 1.000 | 0.898 | 0.565 | 0.048 |
| 5 (recuperacion) | 1.000 | 1.000 | 0.898 | 0.565 | 0.962 |

Pasos hasta 90 % (probe, rejilla 100, mediana): copy-48: 300; copy-128: 200; copia-inversa: 1000; asociacion: no llega [3 sin llegar]; recuperacion: 1100

## packnet50 (n=1)

Precisión por símbolo, media entre semillas (fila = tras la fase, columna = tarea evaluada)

| Tras fase | copy-48 | copy-128 | copia-inversa | asociacion | recuperacion |
|---|---|---|---|---|---|
| 1 (copy-48) | 1.000 | 0.094 | 0.042 | 0.080 | 0.046 |
| 2 (copy-128) | 1.000 | 1.000 | 0.059 | 0.049 | 0.034 |
| 3 (copia-inversa) | 1.000 | 1.000 | 0.930 | 0.048 | 0.043 |
| 4 (asociacion) | 1.000 | 1.000 | 0.930 | 0.537 | 0.110 |
| 5 (recuperacion) | 1.000 | 1.000 | 0.930 | 0.537 | 0.598 |

Pasos hasta 90 % (probe, rejilla 100, mediana): copy-48: 300; copy-128: 200; copia-inversa: 1300; asociacion: no llega [1 sin llegar]; recuperacion: no llega [1 sin llegar]

## plain2 (n=3)

Precisión por símbolo, media entre semillas (fila = tras la fase, columna = tarea evaluada)

| Tras fase | copy-48 | copy-128 | copia-inversa | asociacion | recuperacion |
|---|---|---|---|---|---|
| 1 (copy-48) | 1.000 | 0.189 | 0.105 | 0.322 | 0.090 |
| 2 (copy-128) | 0.129 | 1.000 | 0.148 | 0.098 | 0.100 |
| 3 (copia-inversa) | 0.099 | 0.173 | 1.000 | 0.135 | 0.156 |
| 4 (asociacion) | 0.535 | 0.255 | 0.105 | 0.600 | 0.173 |
| 5 (recuperacion) | 0.126 | 0.173 | 0.096 | 0.113 | 1.000 |

Pasos hasta 90 % (probe, rejilla 100, mediana): copy-48: 300; copy-128: 100; copia-inversa: 500; asociacion: no llega [3 sin llegar]; recuperacion: 500

## plain6_heads (n=2)

Precisión por símbolo, media entre semillas (fila = tras la fase, columna = tarea evaluada)

| Tras fase | copy-48 | copy-128 | copia-inversa | asociacion | recuperacion |
|---|---|---|---|---|---|
| 1 (copy-48) | 1.000 | 0.108 | 0.053 | 0.064 | 0.043 |
| 2 (copy-128) | 0.110 | 1.000 | 0.059 | 0.046 | 0.036 |
| 3 (copia-inversa) | 0.108 | 0.112 | 1.000 | 0.057 | 0.037 |
| 4 (asociacion) | 0.139 | 0.098 | 0.105 | 0.592 | 0.057 |
| 5 (recuperacion) | 0.095 | 0.101 | 0.107 | 0.044 | 1.000 |

Pasos hasta 90 % (probe, rejilla 100, mediana): copy-48: 300; copy-128: 100; copia-inversa: 500; asociacion: no llega [2 sin llegar]; recuperacion: 300

## plain6 (n=3)

Precisión por símbolo, media entre semillas (fila = tras la fase, columna = tarea evaluada)

| Tras fase | copy-48 | copy-128 | copia-inversa | asociacion | recuperacion |
|---|---|---|---|---|---|
| 1 (copy-48) | 1.000 | 0.080 | 0.105 | 0.322 | 0.097 |
| 2 (copy-128) | 0.195 | 1.000 | 0.105 | 0.144 | 0.113 |
| 3 (copia-inversa) | 0.086 | 0.116 | 1.000 | 0.101 | 0.093 |
| 4 (asociacion) | 0.547 | 0.107 | 0.098 | 0.585 | 0.261 |
| 5 (recuperacion) | 0.077 | 0.121 | 0.121 | 0.110 | 1.000 |

Pasos hasta 90 % (probe, rejilla 100, mediana): copy-48: 300; copy-128: 100; copia-inversa: 400; asociacion: no llega [3 sin llegar]; recuperacion: 400

## replay6 (n=3)

Precisión por símbolo, media entre semillas (fila = tras la fase, columna = tarea evaluada)

| Tras fase | copy-48 | copy-128 | copia-inversa | asociacion | recuperacion |
|---|---|---|---|---|---|
| 1 (copy-48) | 1.000 | 0.080 | 0.105 | 0.322 | 0.097 |
| 2 (copy-128) | 1.000 | 1.000 | 0.105 | 0.322 | 0.094 |
| 3 (copia-inversa) | 1.000 | 1.000 | 0.999 | 0.219 | 0.125 |
| 4 (asociacion) | 0.905 | 1.000 | 0.804 | 0.605 | 0.279 |
| 5 (recuperacion) | 0.997 | 1.000 | 0.930 | 0.515 | 1.000 |

Pasos hasta 90 % (probe, rejilla 100, mediana): copy-48: 300; copy-128: 100; copia-inversa: 900; asociacion: no llega [3 sin llegar]; recuperacion: 300

## stack_copy (n=3)

Precisión por símbolo, media entre semillas (fila = tras la fase, columna = tarea evaluada)

| Tras fase | copy-48 | copy-128 | copia-inversa | asociacion | recuperacion |
|---|---|---|---|---|---|
| 1 (copy-48) | 1.000 | 0.090 | 0.035 | 0.049 | 0.068 |
| 2 (copy-128) | 1.000 | 1.000 | 0.057 | 0.048 | 0.056 |
| 3 (copia-inversa) | 1.000 | 1.000 | 0.877 | 0.035 | 0.070 |
| 4 (asociacion) | 1.000 | 1.000 | 0.877 | 0.368 | 0.104 |
| 5 (recuperacion) | 1.000 | 1.000 | 0.877 | 0.368 | 0.444 |

Pasos hasta 90 % (probe, rejilla 100, mediana): copy-48: 300; copy-128: 200; copia-inversa: 2000 [2 sin llegar]; asociacion: no llega [3 sin llegar]; recuperacion: no llega [3 sin llegar]

## stack (n=3)

Precisión por símbolo, media entre semillas (fila = tras la fase, columna = tarea evaluada)

| Tras fase | copy-48 | copy-128 | copia-inversa | asociacion | recuperacion |
|---|---|---|---|---|---|
| 1 (copy-48) | 1.000 | 0.090 | 0.035 | 0.049 | 0.068 |
| 2 (copy-128) | 1.000 | 1.000 | 0.064 | 0.038 | 0.064 |
| 3 (copia-inversa) | 1.000 | 1.000 | 0.735 | 0.063 | 0.059 |
| 4 (asociacion) | 1.000 | 1.000 | 0.735 | 0.369 | 0.064 |
| 5 (recuperacion) | 1.000 | 1.000 | 0.735 | 0.369 | 0.514 |

Pasos hasta 90 % (probe, rejilla 100, mediana): copy-48: 300; copy-128: 300; copia-inversa: no llega [3 sin llegar]; asociacion: no llega [3 sin llegar]; recuperacion: no llega [3 sin llegar]

