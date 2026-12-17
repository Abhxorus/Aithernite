# Banco de enrutamiento difícil — PackNet30 sin reentrenar, n=3 semillas (media ± sd)

Condiciones: el cerebro siempre recibe la entrada original; el enrutador recibe una *vista* (orig / marcadores neutralizados / sin marcadores / corrupta 20-40-60 %). Umbrales de rechazo calibrados en validación solo con tareas conocidas (1 % de falsa abstención). Abstención cuenta como 0 en el rendimiento del cerebro completo.

## Vista: orig

| Router | Identificación (tareas distinguibles) | Falsa abstención | Máscara equivocada | Desconocida nueva: rechazo | Desconocida ruido: rechazo | Cerebro completo (5 tareas) | Cobertura |
|---|---|---|---|---|---|---|---|
| oraculo | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | n/a | n/a | 0.921 ± 0.024 | 1.000 ± 0.000 |
| A_buffer | 0.987 ± 0.007 | 0.009 ± 0.001 | 0.004 ± 0.007 | 0.668 ± 0.574 | 0.018 ± 0.032 | 0.913 ± 0.024 | 0.991 ± 0.001 |
| B_prototipos | 0.978 ± 0.004 | 0.022 ± 0.004 | 0.000 ± 0.000 | 1.000 ± 0.000 | 0.045 ± 0.020 | 0.904 ± 0.028 | 0.978 ± 0.004 |
| D_interna | 0.855 ± 0.021 | 0.024 ± 0.002 | 0.121 ± 0.022 | 0.052 ± 0.062 | 0.065 ± 0.000 | 0.841 ± 0.020 | 0.976 ± 0.002 |
| aleatorio | 0.187 ± 0.009 | 0.000 ± 0.000 | 0.813 ± 0.009 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.283 ± 0.012 | 1.000 ± 0.000 |
| B_aug | 0.975 ± 0.009 | 0.025 ± 0.009 | 0.000 ± 0.000 | 1.000 ± 0.000 | 0.040 ± 0.023 | 0.899 ± 0.033 | 0.975 ± 0.009 |

## Vista: neutral

| Router | Identificación (tareas distinguibles) | Falsa abstención | Máscara equivocada | Ambiguas: abstención correcta | Ambiguas: máscara equivocada | Desconocida nueva: rechazo | Desconocida ruido: rechazo | Cerebro completo (5 tareas) | Cobertura |
|---|---|---|---|---|---|---|---|---|---|
| oraculo | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | n/a | n/a | 0.921 ± 0.024 | 1.000 ± 0.000 |
| A_buffer | 0.653 ± 0.019 | 0.006 ± 0.006 | 0.341 ± 0.013 | 0.025 ± 0.024 | 0.487 ± 0.013 | 0.668 ± 0.574 | 0.018 ± 0.032 | 0.542 ± 0.006 | 0.987 ± 0.006 |
| B_prototipos | 0.643 ± 0.003 | 0.023 ± 0.003 | 0.333 ± 0.000 | 0.058 ± 0.015 | 0.473 ± 0.006 | 1.000 ± 0.000 | 0.045 ± 0.020 | 0.532 ± 0.009 | 0.963 ± 0.004 |
| D_interna | 0.734 ± 0.036 | 0.034 ± 0.006 | 0.232 ± 0.037 | 0.028 ± 0.010 | 0.605 ± 0.033 | 0.052 ± 0.062 | 0.065 ± 0.000 | 0.619 ± 0.029 | 0.968 ± 0.006 |
| aleatorio | 0.207 ± 0.013 | 0.000 ± 0.000 | 0.793 ± 0.013 | 0.000 ± 0.000 | 0.782 ± 0.006 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.304 ± 0.010 | 1.000 ± 0.000 |
| B_aug | 0.651 ± 0.010 | 0.044 ± 0.008 | 0.306 ± 0.017 | 0.065 ± 0.035 | 0.464 ± 0.017 | 1.000 ± 0.000 | 0.040 ± 0.023 | 0.531 ± 0.013 | 0.948 ± 0.018 |

## Vista: sin_marcador

| Router | Identificación (tareas distinguibles) | Falsa abstención | Máscara equivocada | Ambiguas: abstención correcta | Ambiguas: máscara equivocada | Desconocida nueva: rechazo | Desconocida ruido: rechazo | Cerebro completo (5 tareas) | Cobertura |
|---|---|---|---|---|---|---|---|---|---|
| oraculo | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | n/a | n/a | 0.921 ± 0.024 | 1.000 ± 0.000 |
| A_buffer | 0.342 ± 0.014 | 0.037 ± 0.016 | 0.622 ± 0.004 | 0.012 ± 0.022 | 0.987 ± 0.023 | 0.668 ± 0.574 | 0.018 ± 0.032 | 0.264 ± 0.030 | 0.973 ± 0.003 |
| B_prototipos | 0.309 ± 0.007 | 0.422 ± 0.003 | 0.269 ± 0.004 | 0.073 ± 0.023 | 0.927 ± 0.023 | 1.000 ± 0.000 | 0.045 ± 0.020 | 0.215 ± 0.018 | 0.718 ± 0.010 |
| D_interna | 0.652 ± 0.051 | 0.068 ± 0.029 | 0.281 ± 0.042 | 0.026 ± 0.009 | 0.809 ± 0.140 | 0.052 ± 0.062 | 0.065 ± 0.000 | 0.500 ± 0.014 | 0.949 ± 0.020 |
| aleatorio | 0.202 ± 0.010 | 0.000 ± 0.000 | 0.798 ± 0.010 | 0.000 ± 0.000 | 0.791 ± 0.010 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.298 ± 0.019 | 1.000 ± 0.000 |
| B_aug | 0.509 ± 0.025 | 0.204 ± 0.027 | 0.287 ± 0.002 | 0.053 ± 0.023 | 0.947 ± 0.023 | 1.000 ± 0.000 | 0.040 ± 0.023 | 0.348 ± 0.027 | 0.856 ± 0.024 |

## Vista: corrupta20

| Router | Identificación (tareas distinguibles) | Falsa abstención | Máscara equivocada | Desconocida nueva: rechazo | Desconocida ruido: rechazo | Cerebro completo (5 tareas) | Cobertura |
|---|---|---|---|---|---|---|---|
| oraculo | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | n/a | n/a | 0.921 ± 0.024 | 1.000 ± 0.000 |
| A_buffer | 0.839 ± 0.001 | 0.016 ± 0.004 | 0.145 ± 0.004 | 0.545 ± 0.442 | 0.017 ± 0.029 | 0.793 ± 0.021 | 0.984 ± 0.004 |
| B_prototipos | 0.833 ± 0.006 | 0.061 ± 0.004 | 0.106 ± 0.003 | 0.902 ± 0.012 | 0.055 ± 0.018 | 0.784 ± 0.025 | 0.939 ± 0.004 |
| D_interna | 0.787 ± 0.010 | 0.034 ± 0.006 | 0.179 ± 0.007 | 0.072 ± 0.078 | 0.060 ± 0.017 | 0.789 ± 0.034 | 0.966 ± 0.006 |
| aleatorio | 0.201 ± 0.008 | 0.000 ± 0.000 | 0.799 ± 0.008 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.295 ± 0.004 | 1.000 ± 0.000 |
| B_aug | 0.846 ± 0.007 | 0.045 ± 0.006 | 0.109 ± 0.003 | 0.878 ± 0.016 | 0.035 ± 0.025 | 0.798 ± 0.029 | 0.955 ± 0.006 |

## Vista: corrupta40

| Router | Identificación (tareas distinguibles) | Falsa abstención | Máscara equivocada | Desconocida nueva: rechazo | Desconocida ruido: rechazo | Cerebro completo (5 tareas) | Cobertura |
|---|---|---|---|---|---|---|---|
| oraculo | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | n/a | n/a | 0.921 ± 0.024 | 1.000 ± 0.000 |
| A_buffer | 0.678 ± 0.033 | 0.015 ± 0.002 | 0.306 ± 0.032 | 0.377 ± 0.318 | 0.015 ± 0.026 | 0.655 ± 0.044 | 0.985 ± 0.002 |
| B_prototipos | 0.671 ± 0.035 | 0.121 ± 0.019 | 0.208 ± 0.017 | 0.773 ± 0.025 | 0.053 ± 0.028 | 0.631 ± 0.047 | 0.879 ± 0.019 |
| D_interna | 0.703 ± 0.052 | 0.033 ± 0.018 | 0.263 ± 0.037 | 0.070 ± 0.087 | 0.057 ± 0.032 | 0.720 ± 0.061 | 0.967 ± 0.018 |
| aleatorio | 0.203 ± 0.007 | 0.000 ± 0.000 | 0.797 ± 0.007 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.298 ± 0.009 | 1.000 ± 0.000 |
| B_aug | 0.719 ± 0.029 | 0.064 ± 0.010 | 0.217 ± 0.023 | 0.713 ± 0.023 | 0.038 ± 0.013 | 0.687 ± 0.042 | 0.936 ± 0.010 |

## Vista: corrupta60

| Router | Identificación (tareas distinguibles) | Falsa abstención | Máscara equivocada | Desconocida nueva: rechazo | Desconocida ruido: rechazo | Cerebro completo (5 tareas) | Cobertura |
|---|---|---|---|---|---|---|---|
| oraculo | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | n/a | n/a | 0.921 ± 0.024 | 1.000 ± 0.000 |
| A_buffer | 0.524 ± 0.019 | 0.020 ± 0.002 | 0.457 ± 0.018 | 0.277 ± 0.223 | 0.017 ± 0.029 | 0.530 ± 0.031 | 0.980 ± 0.002 |
| B_prototipos | 0.511 ± 0.018 | 0.169 ± 0.009 | 0.321 ± 0.009 | 0.708 ± 0.021 | 0.042 ± 0.020 | 0.500 ± 0.024 | 0.831 ± 0.009 |
| D_interna | 0.632 ± 0.039 | 0.041 ± 0.017 | 0.327 ± 0.023 | 0.087 ± 0.068 | 0.070 ± 0.043 | 0.671 ± 0.056 | 0.959 ± 0.017 |
| aleatorio | 0.209 ± 0.018 | 0.000 ± 0.000 | 0.791 ± 0.018 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.301 ± 0.017 | 1.000 ± 0.000 |
| B_aug | 0.579 ± 0.024 | 0.090 ± 0.021 | 0.331 ± 0.004 | 0.640 ± 0.018 | 0.027 ± 0.006 | 0.574 ± 0.024 | 0.910 ± 0.021 |

## Coste de elegir mal la máscara (precisión de la tarea en fila con la máscara de la columna, sin enrutador)

| Real \ máscara | copy-48 | copy-128 | copia-inversa | asociacion | recuperacion |
|---|---|---|---|---|---|
| copy-48 | 1.000 | 0.180 | 0.090 | 0.528 | 0.094 |
| copy-128 | 0.072 | 1.000 | 0.084 | 0.109 | 0.096 |
| copia-inversa | 0.098 | 0.101 | 0.905 | 0.112 | 0.095 |
| asociacion | 0.332 | 0.139 | 0.128 | 0.556 | 0.100 |
| recuperacion | 0.102 | 0.093 | 0.147 | 0.146 | 0.963 |

## Uso compartido de pesos protegidos (ablación)

Se anulan los pesos propiedad de la tarea k dentro de la máscara de la tarea t>k, y se compara con anular el mismo número de pesos al azar de esa máscara.

| Tarea evaluada | Pesos de | n pesos | Precisión completa | Sin pesos de k | Control aleatorio | Caída (k) | Caída (control) |
|---|---|---|---|---|---|---|---|
| copy-128 | copy-48 | 10476 | 1.000 | 0.093 | 0.161 | +0.907 | +0.839 |
| copia-inversa | copy-48 | 10476 | 0.905 | 0.071 | 0.110 | +0.834 | +0.795 |
| copia-inversa | copy-128 | 7320 | 0.905 | 0.107 | 0.075 | +0.798 | +0.830 |
| asociacion | copy-48 | 10476 | 0.556 | 0.090 | 0.105 | +0.465 | +0.451 |
| asociacion | copy-128 | 7320 | 0.556 | 0.114 | 0.080 | +0.442 | +0.475 |
| asociacion | copia-inversa | 5130 | 0.556 | 0.101 | 0.091 | +0.455 | +0.465 |
| recuperacion | copy-48 | 10476 | 0.963 | 0.077 | 0.090 | +0.886 | +0.873 |
| recuperacion | copy-128 | 7320 | 0.963 | 0.105 | 0.096 | +0.858 | +0.867 |
| recuperacion | copia-inversa | 5130 | 0.963 | 0.095 | 0.089 | +0.868 | +0.874 |
| recuperacion | asociacion | 3588 | 0.963 | 0.113 | 0.093 | +0.850 | +0.870 |

## Memoria y coste

| Concepto | Valor |
|---|---|
| A: MLP + buffer (5 tareas, bytes) | 24884.0 |
| A: buffer por tarea (bytes) | 4224.0 |
| B: por tarea (bytes) | 264.0 |
| D: por tarea (bytes) | 512.0 |
| D: estandarización (bytes, una vez) | 512.0 |
| A/B: extracción de características (µs/prompt) | 0.1 |
| D: pasada del cerebro con máscara 0 + características (µs/prompt) | 648.8 |
| Referencia: pasada completa del cerebro, máscara 5 (µs/secuencia) | 478.0 |

(Latencias medidas en CPU compartida con otras corridas; solo sirven como orden de magnitud.)
