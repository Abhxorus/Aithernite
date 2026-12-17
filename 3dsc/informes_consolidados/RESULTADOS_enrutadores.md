# Enrutamiento de máscaras sin indicar la tarea (packnet30, tras la fase 5, n=3 semillas)

## Nivel 2: rendimiento del cerebro completo (precisión por símbolo, media ± sd entre semillas)

| Router | copy-48 | copy-128 | copia-inversa | asociacion | recuperacion | Media 5 tareas | Identificación media |
|---|---|---|---|---|---|---|---|
| oracle | 1.000 | 1.000 | 0.898 | 0.565 | 0.962 | 0.885 ± 0.017 | 1.000 |
| A_seq | 0.100 | 0.087 | 0.105 | 0.098 | 0.962 | 0.270 ± 0.015 | 0.200 |
| A_buf | 1.000 | 1.000 | 0.898 | 0.565 | 0.962 | 0.885 ± 0.017 | 1.000 |
| B | 1.000 | 1.000 | 0.898 | 0.565 | 0.962 | 0.885 ± 0.017 | 1.000 |
| aleatorio | 0.391 | 0.237 | 0.252 | 0.253 | 0.269 | 0.280 ± 0.008 | 0.188 |
| A_buf_ruido | 1.000 | 1.000 | 0.898 | 0.565 | 0.962 | 0.885 ± 0.017 | 1.000 |
| B_ruido | 1.000 | 1.000 | 0.898 | 0.565 | 0.962 | 0.885 ± 0.017 | 1.000 |

## Nivel 1: matriz de confusión (filas = tarea real, columnas = máscara elegida; % sobre n semillas × 200 secuencias)

**oracle**

| Real \ elegida | copy-48 | copy-128 | copia-inversa | asociacion | recuperacion |
|---|---|---|---|---|---|
| copy-48 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| copy-128 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 |
| copia-inversa | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 |
| asociacion | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 |
| recuperacion | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 |

**A_seq**

| Real \ elegida | copy-48 | copy-128 | copia-inversa | asociacion | recuperacion |
|---|---|---|---|---|---|
| copy-48 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 |
| copy-128 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 |
| copia-inversa | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 |
| asociacion | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 |
| recuperacion | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 |

**A_buf**

| Real \ elegida | copy-48 | copy-128 | copia-inversa | asociacion | recuperacion |
|---|---|---|---|---|---|
| copy-48 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| copy-128 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 |
| copia-inversa | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 |
| asociacion | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 |
| recuperacion | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 |

**B**

| Real \ elegida | copy-48 | copy-128 | copia-inversa | asociacion | recuperacion |
|---|---|---|---|---|---|
| copy-48 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| copy-128 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 |
| copia-inversa | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 |
| asociacion | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 |
| recuperacion | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 |

**aleatorio**

| Real \ elegida | copy-48 | copy-128 | copia-inversa | asociacion | recuperacion |
|---|---|---|---|---|---|
| copy-48 | 20.8 | 21.7 | 16.7 | 20.3 | 20.5 |
| copy-128 | 20.5 | 17.2 | 19.2 | 24.2 | 19.0 |
| copia-inversa | 17.8 | 22.7 | 17.5 | 21.5 | 20.5 |
| asociacion | 21.0 | 19.3 | 19.5 | 20.0 | 20.2 |
| recuperacion | 20.8 | 22.0 | 20.8 | 18.0 | 18.3 |

**A_buf_ruido**

| Real \ elegida | copy-48 | copy-128 | copia-inversa | asociacion | recuperacion |
|---|---|---|---|---|---|
| copy-48 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| copy-128 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 |
| copia-inversa | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 |
| asociacion | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 |
| recuperacion | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 |

**B_ruido**

| Real \ elegida | copy-48 | copy-128 | copia-inversa | asociacion | recuperacion |
|---|---|---|---|---|---|
| copy-48 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| copy-128 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 |
| copia-inversa | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 |
| asociacion | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 |
| recuperacion | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 |

## Coste de elegir mal: precisión de la tarea (fila) usando la máscara de otra tarea (columna), modelo final

| Real \ máscara | copy-48 | copy-128 | copia-inversa | asociacion | recuperacion |
|---|---|---|---|---|---|
| copy-48 | 1.000 | 0.187 | 0.088 | 0.535 | 0.100 |
| copy-128 | 0.066 | 1.000 | 0.094 | 0.097 | 0.087 |
| copia-inversa | 0.110 | 0.106 | 0.898 | 0.113 | 0.105 |
| asociacion | 0.322 | 0.150 | 0.133 | 0.565 | 0.098 |
| recuperacion | 0.098 | 0.089 | 0.143 | 0.151 | 0.962 |
