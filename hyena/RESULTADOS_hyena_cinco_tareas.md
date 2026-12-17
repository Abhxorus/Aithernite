# Hyena en el experimento de cinco tareas (versión experimental, sin replay)

Protocolo idéntico al del SSM multiescala: semillas 101-105, 6000 pasos por fase, batch 16, lr 3e-3 (calentamiento 10 %, coseno a 10 %), AdamW reiniciado por fase, mismo orden de tareas, mismos generadores y mismos conjuntos de evaluación (200 secuencias nuevas por tarea, forzado de profesor, azar ≈ 0.1).
Sin replay ni inferencia incremental.

## Configuración real
- Hyena orden 2: 5 capas, d_model 24, filtro FFN de ancho 32, conv corta 3, **28,912 parámetros** (SSM multiescala: 28,548; +1.3 %).
- Memoria máxima por proceso (maxrss): Hyena 57 MB; SSM 54 MB (el SSM usaba checkpoint stride 16; Hyena guarda todas las activaciones).
- Tiempo total por semilla: Hyena 1,872 s de media (1,742-2,068); SSM 2,312 s ± 374.

## Diferencias de configuración que limitan la comparación directa
1. Forma distinta con presupuesto casi igual: Hyena 5 capas x d24; SSM 3 capas x d64. La forma de Hyena salió de una rejilla por cercanía al presupuesto, no de ajuste fino.
2. Hyena no tiene lr, frecuencia del seno ni constantes de decaimiento ajustados (el paper recomienda lr menores que en GPT); se usó 3e-3 como en el SSM.
3. Tiempos: las corridas de Hyena fueron 2 procesos en paralelo en 2 núcleos; las del SSM también en paralelo con otras cargas (de ahí su sd alta). Los tiempos son orientativos, no un benchmark controlado. Hyena usa convolución directa O(T²), no FFT.
4. Pasos hasta 90/99 %: Hyena se midió cada 50 pasos y el SSM cada 250. Se dan ambas rejillas; la de 250 es la comparable. Probe de 64 secuencias, ruidoso.
5. TinyGPT no se ejecutó en las cinco tareas; solo hay resultados de copy-48 y copy-128 de una sola tarea (fase B, protocolo de entonces): 1.000 en 5/5 semillas, 324 s y 909 s. No se puede comparar retención ni asociación con TinyGPT con datos existentes.


## Hyena: exactitud por símbolo de las 5 tareas tras cada fase (media ± sd, 5 semillas: [101, 102, 103, 104, 105])

| Tras fase | copy-48 | copy-128 | copia-inversa | asociacion | recuperacion |
|---|---|---|---|---|---|
| 1 (copy-48) | 1.000 ± 0.000 | 0.089 ± 0.031 | 0.103 ± 0.013 | 0.322 ± 0.024 | 0.097 ± 0.012 |
| 2 (copy-128) | 0.153 ± 0.145 | 1.000 ± 0.000 | 0.129 ± 0.022 | 0.152 ± 0.053 | 0.114 ± 0.037 |
| 3 (copia-inversa) | 0.093 ± 0.014 | 0.137 ± 0.062 | 1.000 ± 0.000 | 0.105 ± 0.008 | 0.100 ± 0.015 |
| 4 (asociacion) | 0.497 ± 0.063 | 0.110 ± 0.015 | 0.095 ± 0.019 | 0.601 ± 0.024 | 0.265 ± 0.033 |
| 5 (recuperacion) | 0.084 ± 0.036 | 0.106 ± 0.021 | 0.116 ± 0.011 | 0.090 ± 0.023 | 1.000 ± 0.000 |

Exactitud por secuencia completa al final de la fase 5: copy-48 0.000 ± 0.000 | copy-128 0.000 ± 0.000 | copia-inversa 0.000 ± 0.000 | asociacion 0.000 ± 0.000 | recuperacion 1.000 ± 0.000

Exactitud media sobre las 5 tareas al final (media ± sd entre semillas): 0.279 ± 0.007
Exactitud media sobre las 4 tareas ya vistas (T1-T4) al final: 0.099 ± 0.009

Retención (propia fase → final) por tarea, media:  copy-48 1.000 → 0.084; copy-128 1.000 → 0.106; copia-inversa 1.000 → 0.116; asociacion 0.601 → 0.090

### Pasos hasta 90 % / 99 % (exactitud por símbolo en probe de 64 secuencias) por fase — mediana [semillas que no llegan]; rejilla de 250 pasos (comparable) y rejilla fina (solo Hyena, 50)

| Fase | 90 % (rej. 250) | 99 % (rej. 250) | 90 % (rej. fina) | 99 % (rej. fina) |
|---|---|---|---|---|
| 1 copy-48 | 500 [0 sin llegar] | 500 [0 sin llegar] | 350 [0 sin llegar] | 350 [0 sin llegar] |
| 2 copy-128 | 250 [0 sin llegar] | 250 [0 sin llegar] | 50 [0 sin llegar] | 100 [0 sin llegar] |
| 3 copia-inversa | 750 [0 sin llegar] | 1750 [0 sin llegar] | 650 [0 sin llegar] | 1300 [0 sin llegar] |
| 4 asociacion | n/d [5 sin llegar] | n/d [5 sin llegar] | n/d [5 sin llegar] | n/d [5 sin llegar] |
| 5 recuperacion | 750 [0 sin llegar] | 1000 [0 sin llegar] | 600 [0 sin llegar] | 700 [0 sin llegar] |

### Tiempo por fase (s, media ± sd) y total; memoria máxima

| Fase | Tiempo |
|---|---|
| 1 copy-48 | 251.557 ± 6.681 |
| 2 copy-128 | 907.118 ± 108.481 |
| 3 copia-inversa | 249.181 ± 7.023 |
| 4 asociacion | 247.274 ± 4.289 |
| 5 recuperacion | 211.027 ± 4.987 |

Tiempo total por semilla: 1872 s ± 120; memoria máxima (maxrss): 56 MB

Por semilla, símbolo final T1..T5: 101: 0.102 0.106 0.101 0.101 1.000; 102: 0.081 0.106 0.116 0.060 1.000; 103: 0.129 0.077 0.129 0.070 1.000; 104: 0.033 0.102 0.110 0.111 1.000; 105: 0.077 0.136 0.126 0.106 1.000

## SSM multiescala: exactitud por símbolo de las 5 tareas tras cada fase (media ± sd, 5 semillas: [101, 102, 103, 104, 105])

| Tras fase | copy-48 | copy-128 | copia-inversa | asociacion | recuperacion |
|---|---|---|---|---|---|
| 1 (copy-48) | 1.000 ± 0.001 | 0.996 ± 0.004 | 0.219 ± 0.025 | 0.442 ± 0.059 | 0.336 ± 0.082 |
| 2 (copy-128) | 0.999 ± 0.001 | 1.000 ± 0.000 | 0.222 ± 0.033 | 0.410 ± 0.045 | 0.313 ± 0.100 |
| 3 (copia-inversa) | 0.345 ± 0.070 | 0.297 ± 0.068 | 1.000 ± 0.000 | 0.231 ± 0.093 | 0.155 ± 0.047 |
| 4 (asociacion) | 0.483 ± 0.061 | 0.422 ± 0.046 | 0.237 ± 0.069 | 0.986 ± 0.028 | 0.277 ± 0.044 |
| 5 (recuperacion) | 0.422 ± 0.376 | 0.298 ± 0.302 | 0.129 ± 0.045 | 0.183 ± 0.132 | 0.971 ± 0.048 |

Exactitud por secuencia completa al final de la fase 5: copy-48 0.170 ± 0.380 | copy-128 0.025 ± 0.056 | copia-inversa 0.000 ± 0.000 | asociacion 0.001 ± 0.002 | recuperacion 0.844 ± 0.209

Exactitud media sobre las 5 tareas al final (media ± sd entre semillas): 0.400 ± 0.156
Exactitud media sobre las 4 tareas ya vistas (T1-T4) al final: 0.258 ± 0.199

Retención (propia fase → final) por tarea, media:  copy-48 1.000 → 0.422; copy-128 1.000 → 0.298; copia-inversa 1.000 → 0.129; asociacion 0.986 → 0.183

### Pasos hasta 90 % / 99 % (exactitud por símbolo en probe de 64 secuencias) por fase — mediana [semillas que no llegan]; rejilla de 250 pasos (comparable) y rejilla fina (solo Hyena, 50)

| Fase | 90 % (rej. 250) | 99 % (rej. 250) | 90 % (rej. fina) | 99 % (rej. fina) |
|---|---|---|---|---|
| 1 copy-48 | 1000 [0 sin llegar] | 1750 [0 sin llegar] | — | — |
| 2 copy-128 | 250 [0 sin llegar] | 250 [0 sin llegar] | — | — |
| 3 copia-inversa | 500 [0 sin llegar] | 1000 [0 sin llegar] | — | — |
| 4 asociacion | 1000 [0 sin llegar] | 2125 [1 sin llegar] | — | — |
| 5 recuperacion | 3000 [0 sin llegar] | 4625 [1 sin llegar] | — | — |

### Tiempo por fase (s, media ± sd) y total; memoria máxima

| Fase | Tiempo |
|---|---|
| 1 copy-48 | 371.307 ± 66.982 |
| 2 copy-128 | 904.317 ± 133.994 |
| 3 copia-inversa | 357.031 ± 64.314 |
| 4 asociacion | 358.878 ± 64.153 |
| 5 recuperacion | 312.980 ± 54.324 |

Tiempo total por semilla: 2312 s ± 374; memoria máxima (maxrss): 53 MB

Por semilla, símbolo final T1..T5: 101: 0.287 0.106 0.099 0.084 0.989; 102: 0.109 0.105 0.101 0.120 0.999; 103: 0.624 0.328 0.138 0.396 0.886; 104: 0.111 0.139 0.102 0.090 0.990; 105: 0.980 0.812 0.203 0.225 0.989
## Lectura (hechos medidos; las explicaciones son hipótesis sin probar)
- Cada tarea se aprende al 100 % (por símbolo y por secuencia) en copy-48, copy-128, copia inversa y recuperación; la asociación se estanca en **0.60 ± 0.02** (curvas planas desde ~paso 2000-3000 en las 5 semillas; el SSM llegaba a 0.986). Por secuencia completa, la asociación es 0.000.
- Olvido catastrófico casi total y más fuerte que en el SSM: tras la fase 5 las tareas T1-T4 están en 0.08-0.12 (azar ≈ 0.1) en todas las semillas (SSM: 0.42/0.30/0.13/0.18 de media, con mucha variación entre semillas). Media final sobre las 5 tareas: Hyena 0.279 ± 0.007; SSM 0.400 ± 0.156. La baja desviación de Hyena es porque todas las semillas olvidan igual.
- Sin transferencia hacia adelante: tras copy-48, copy-128 está en 0.09 (SSM: 0.996 porque aprende una regla general de copia). Pero copy-128 se aprende después en ≤100 pasos (SSM: 250); es decir, hay ahorro al reaprender aunque no haya retención. Hipótesis: la estructura "copiar con un pico de filtro" persiste y solo se desplaza el retardo; no verificada.
- Tras la fase 4, copy-48 sube a 0.50 sin entrenarse. Hipótesis: asociación comparte parte de la solución posicional con copy-48; no verificada.
- La asociación no es una prueba limpia de contenido frente a posición: en ella los pares ocupan posiciones fijas y solo cambia el orden de consulta, así que 0.60 puede mezclar recuperación por contenido y atajos posicionales. Un diagnóstico limpio requeriría variar el retardo y las posiciones de los pares (no hecho).
- Pasos a 99 % (rejilla 250, mediana): Hyena 500 / 250 / 1750 / no llega / 875 en T1-T5; SSM 1750 / 250 / 1000 / 2125 / 4625. Hyena es más rápido en copy-48 y recuperación, más lento en copia inversa y no resuelve la asociación en 6000 pasos.
