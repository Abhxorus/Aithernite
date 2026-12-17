# Batería secuencial v8.2 — MLP, GRU y TinyGPT con supervisión comparable

Semillas: 10 (cada una con corpus propios de entrenamiento y evaluación, e inicialización propia). Presupuesto = decisiones con contexto completo (una ventana = una decisión). Lote 32. Evaluación sobre 3000 posiciones por corpus.

Corpus: **misma** = misma gramática, frases nuevas; **composicional** = frases con pares sujeto-verbo o verbo-objeto que nunca aparecen en entrenamiento (acierto medido en los caracteres de la palabra del par); **otra** = otra gramática con otras palabras (transferencia, se espera bajo).

Modos: `sup_ultima` = entropía cruzada solo en la última posición; `sup_todas` = en todas las posiciones de la ventana (más señal por ventana con contextos cortos); `refuerzo` = REINFORCE con recompensa ±1 y línea base (la señal de las SNN del paso 6).

## Tamaños (parámetros) y tasa de aprendizaje calibrada

| Arquitectura | k=2 | k=16 | lr k=2 | lr k=16 |
|---|---|---|---|---|
| mlp | 26995 | 27455 | 0.01 | 0.01 |
| gru | 26717 | 27291 | 0.03 | 0.01 |
| tinygpt | 27008 | 27456 | 0.01 | 0.01 |

Calibración: mejor bits de validación con `sup_ultima` y presupuesto 50000 en corpus 1001/2001 (detalle en `calibracion.csv`). La misma lr se usa en todos los modos y presupuestos.

## Contexto 2, 6000 decisiones

| Arquitectura | Modo | Misma: acierto | bits | Misma: verbo/objeto | Composicional: par reservado | Otra gramática | s/corrida |
|---|---|---|---|---|---|---|---|
| mlp | sup_ultima | 50.7 ± 0.8 % | 2.01 ± 0.03 | 42.6 ± 1.6 % | 42.7 ± 2.5 % | 31.0 ± 1.5 % | 0.4 ± 0.0 |
| gru | sup_ultima | 57.1 ± 0.8 % | 1.66 ± 0.02 | 48.7 ± 2.1 % | 50.5 ± 1.7 % | 30.5 ± 0.9 % | 0.3 ± 0.0 |
| tinygpt | sup_ultima | 46.5 ± 0.8 % | 2.37 ± 0.04 | 35.5 ± 1.9 % | 36.2 ± 3.0 % | 32.9 ± 1.5 % | 0.3 ± 0.0 |
| mlp | sup_todas | 49.4 ± 0.7 % | 2.05 ± 0.02 | 41.1 ± 2.0 % | 41.0 ± 2.6 % | 31.5 ± 1.5 % | 0.4 ± 0.0 |
| gru | sup_todas | 57.1 ± 0.9 % | 1.68 ± 0.02 | 48.5 ± 1.7 % | 49.9 ± 2.3 % | 30.6 ± 1.2 % | 0.3 ± 0.0 |
| tinygpt | sup_todas | 45.7 ± 1.4 % | 2.41 ± 0.06 | 35.3 ± 2.9 % | 35.6 ± 2.8 % | 32.4 ± 1.6 % | 0.4 ± 0.0 |
| mlp | refuerzo | 34.3 ± 1.2 % | 16.69 ± 2.99 | 20.1 ± 1.7 % | 20.4 ± 2.5 % | 28.1 ± 1.2 % | 1.0 ± 0.1 |
| gru | refuerzo | 27.7 ± 5.1 % | 24.40 ± 4.35 | 9.0 ± 6.7 % | 9.1 ± 7.5 % | 23.7 ± 3.9 % | 0.6 ± 0.0 |
| tinygpt | refuerzo | 21.5 ± 5.0 % | 14.94 ± 1.86 | 2.5 ± 5.4 % | 2.8 ± 5.9 % | 18.5 ± 4.2 % | 0.7 ± 0.1 |
| n-grama con retroceso | (tabla del corpus de entrenamiento) | 59.4 ± 0.1 % | — | 54.4 ± 0.8 % | 55.8 ± 2.9 % | 30.6 ± 0.5 % | — |
| Constante (símbolo más frecuente) | — | 21.3 ± 0.5 % | — | — | — | — | — |

Diferencias pareadas en acierto «misma» (puntos porcentuales, IC 95 % por bootstrap sobre semillas):

| Comparación | Diferencia | IC 95 % | Lectura |
|---|---|---|---|
| GRU − MLP (sup_ultima) | +6.4 | [+5.6, +7.1] | primero mejor |
| TinyGPT − MLP (sup_ultima) | -4.2 | [-4.6, -3.9] | primero peor |
| TinyGPT − GRU (sup_ultima) | -10.6 | [-11.3, -9.8] | primero peor |
| GRU − MLP (sup_todas) | +7.7 | [+7.0, +8.3] | primero mejor |
| TinyGPT − MLP (sup_todas) | -3.7 | [-4.5, -2.8] | primero peor |
| TinyGPT − GRU (sup_todas) | -11.4 | [-12.1, -10.6] | primero peor |
| GRU − MLP (refuerzo) | -6.6 | [-9.6, -3.2] | primero peor |
| TinyGPT − MLP (refuerzo) | -12.8 | [-15.5, -9.8] | primero peor |
| TinyGPT − GRU (refuerzo) | -6.2 | [-11.9, -1.1] | primero peor |
| mlp: sup_ultima − refuerzo | +16.4 | [+15.4, +17.4] | primero mejor |
| mlp: sup_todas − sup_ultima | -1.3 | [-1.9, -0.8] | primero peor |
| gru: sup_ultima − refuerzo | +29.4 | [+26.3, +32.2] | primero mejor |
| gru: sup_todas − sup_ultima | -0.0 | [-0.6, +0.5] | sin diferencia demostrable |
| tinygpt: sup_ultima − refuerzo | +25.0 | [+22.3, +27.8] | primero mejor |
| tinygpt: sup_todas − sup_ultima | -0.8 | [-1.6, +0.2] | sin diferencia demostrable |

## Contexto 2, 50000 decisiones

| Arquitectura | Modo | Misma: acierto | bits | Misma: verbo/objeto | Composicional: par reservado | Otra gramática | s/corrida |
|---|---|---|---|---|---|---|---|
| mlp | sup_ultima | 58.6 ± 0.5 % | 1.43 ± 0.01 | 52.2 ± 1.9 % | 53.3 ± 2.6 % | 29.7 ± 1.0 % | 3.7 ± 0.2 |
| gru | sup_ultima | 58.9 ± 0.3 % | 1.42 ± 0.01 | 53.0 ± 2.2 % | 54.0 ± 3.9 % | 30.0 ± 1.1 % | 2.1 ± 0.2 |
| tinygpt | sup_ultima | 58.6 ± 0.6 % | 1.47 ± 0.01 | 52.6 ± 1.9 % | 54.0 ± 2.2 % | 30.1 ± 1.8 % | 2.7 ± 0.2 |
| mlp | sup_todas | 59.0 ± 0.6 % | 1.43 ± 0.01 | 53.0 ± 2.2 % | 53.7 ± 2.9 % | 30.1 ± 1.4 % | 3.6 ± 0.2 |
| gru | sup_todas | 58.7 ± 0.5 % | 1.42 ± 0.01 | 53.2 ± 2.7 % | 53.7 ± 2.8 % | 30.0 ± 1.7 % | 2.2 ± 0.1 |
| tinygpt | sup_todas | 58.4 ± 0.6 % | 1.54 ± 0.02 | 51.0 ± 2.4 % | 51.6 ± 3.1 % | 30.1 ± 1.7 % | 2.8 ± 0.2 |
| mlp | refuerzo | 36.3 ± 2.3 % | 23.68 ± 0.93 | 23.1 ± 2.3 % | 22.7 ± 2.8 % | 28.4 ± 2.7 % | 8.5 ± 0.3 |
| gru | refuerzo | 34.1 ± 5.7 % | 21.47 ± 2.90 | 21.0 ± 8.0 % | 20.7 ± 8.2 % | 26.2 ± 3.2 % | 4.7 ± 0.1 |
| tinygpt | refuerzo | 26.4 ± 4.6 % | 17.27 ± 4.83 | 8.5 ± 6.9 % | 9.2 ± 7.6 % | 22.2 ± 2.6 % | 5.8 ± 0.3 |
| n-grama con retroceso | (tabla del corpus de entrenamiento) | 59.4 ± 0.1 % | — | 54.4 ± 0.8 % | 55.8 ± 2.9 % | 30.6 ± 0.5 % | — |
| Constante (símbolo más frecuente) | — | 21.3 ± 0.5 % | — | — | — | — | — |

Diferencias pareadas en acierto «misma» (puntos porcentuales, IC 95 % por bootstrap sobre semillas):

| Comparación | Diferencia | IC 95 % | Lectura |
|---|---|---|---|
| GRU − MLP (sup_ultima) | +0.3 | [+0.1, +0.6] | primero mejor |
| TinyGPT − MLP (sup_ultima) | -0.1 | [-0.4, +0.2] | sin diferencia demostrable |
| TinyGPT − GRU (sup_ultima) | -0.4 | [-0.7, -0.1] | primero peor |
| GRU − MLP (sup_todas) | -0.3 | [-0.5, -0.1] | primero peor |
| TinyGPT − MLP (sup_todas) | -0.6 | [-1.1, -0.2] | primero peor |
| TinyGPT − GRU (sup_todas) | -0.3 | [-0.8, +0.0] | sin diferencia demostrable |
| GRU − MLP (refuerzo) | -2.2 | [-5.7, +1.1] | sin diferencia demostrable |
| TinyGPT − MLP (refuerzo) | -9.9 | [-12.7, -6.8] | primero peor |
| TinyGPT − GRU (refuerzo) | -7.7 | [-11.4, -4.1] | primero peor |
| mlp: sup_ultima − refuerzo | +22.3 | [+21.0, +23.8] | primero mejor |
| mlp: sup_todas − sup_ultima | +0.3 | [+0.2, +0.5] | primero mejor |
| gru: sup_ultima − refuerzo | +24.8 | [+21.8, +28.4] | primero mejor |
| gru: sup_todas − sup_ultima | -0.3 | [-0.5, -0.0] | primero peor |
| tinygpt: sup_ultima − refuerzo | +32.1 | [+29.3, +34.7] | primero mejor |
| tinygpt: sup_todas − sup_ultima | -0.2 | [-0.8, +0.3] | sin diferencia demostrable |

## Contexto 16, 6000 decisiones

| Arquitectura | Modo | Misma: acierto | bits | Misma: verbo/objeto | Composicional: par reservado | Otra gramática | s/corrida |
|---|---|---|---|---|---|---|---|
| mlp | sup_ultima | 63.6 ± 1.1 % | 1.64 ± 0.04 | 53.4 ± 1.9 % | 49.8 ± 2.4 % | 30.3 ± 1.0 % | 1.9 ± 0.1 |
| gru | sup_ultima | 58.3 ± 2.3 % | 1.89 ± 0.08 | 47.5 ± 3.6 % | 48.0 ± 4.1 % | 34.2 ± 1.6 % | 1.9 ± 0.1 |
| tinygpt | sup_ultima | 45.0 ± 1.5 % | 2.50 ± 0.07 | 32.0 ± 2.2 % | 32.9 ± 2.3 % | 34.4 ± 1.4 % | 2.7 ± 0.1 |
| mlp | sup_todas | 82.4 ± 0.6 % | 0.75 ± 0.03 | 75.2 ± 1.2 % | 66.5 ± 2.6 % | 30.6 ± 0.7 % | 2.0 ± 0.1 |
| gru | sup_todas | 83.8 ± 0.4 % | 0.70 ± 0.02 | 76.4 ± 0.7 % | 75.1 ± 2.7 % | 34.4 ± 1.6 % | 1.8 ± 0.1 |
| tinygpt | sup_todas | 64.9 ± 2.5 % | 1.51 ± 0.10 | 55.1 ± 3.2 % | 54.2 ± 3.6 % | 32.5 ± 1.3 % | 2.6 ± 0.2 |
| mlp | refuerzo | 29.9 ± 5.1 % | 18.42 ± 6.96 | 13.0 ± 7.6 % | 13.0 ± 7.4 % | 25.4 ± 2.8 % | 4.4 ± 0.3 |
| gru | refuerzo | 23.6 ± 7.9 % | 16.99 ± 4.86 | 13.7 ± 9.6 % | 14.0 ± 10.1 % | 20.4 ± 6.8 % | 4.1 ± 0.3 |
| tinygpt | refuerzo | 18.1 ± 5.7 % | 14.97 ± 2.48 | 4.7 ± 8.5 % | 5.3 ± 9.7 % | 16.9 ± 5.3 % | 5.5 ± 0.4 |
| n-grama con retroceso | (tabla del corpus de entrenamiento) | 85.5 ± 0.6 % | — | 78.7 ± 1.2 % | 71.4 ± 1.4 % | 31.6 ± 0.8 % | — |
| Constante (símbolo más frecuente) | — | 21.3 ± 0.5 % | — | — | — | — | — |

Diferencias pareadas en acierto «misma» (puntos porcentuales, IC 95 % por bootstrap sobre semillas):

| Comparación | Diferencia | IC 95 % | Lectura |
|---|---|---|---|
| GRU − MLP (sup_ultima) | -5.3 | [-6.9, -3.8] | primero peor |
| TinyGPT − MLP (sup_ultima) | -18.6 | [-19.8, -17.3] | primero peor |
| TinyGPT − GRU (sup_ultima) | -13.3 | [-15.0, -11.7] | primero peor |
| GRU − MLP (sup_todas) | +1.4 | [+1.0, +1.8] | primero mejor |
| TinyGPT − MLP (sup_todas) | -17.5 | [-18.9, -15.9] | primero peor |
| TinyGPT − GRU (sup_todas) | -18.9 | [-20.2, -17.5] | primero peor |
| GRU − MLP (refuerzo) | -6.3 | [-11.7, -1.2] | primero peor |
| TinyGPT − MLP (refuerzo) | -11.9 | [-17.5, -6.8] | primero peor |
| TinyGPT − GRU (refuerzo) | -5.6 | [-12.2, -0.1] | primero peor |
| mlp: sup_ultima − refuerzo | +33.6 | [+31.0, +36.7] | primero mejor |
| mlp: sup_todas − sup_ultima | +18.8 | [+18.3, +19.3] | primero mejor |
| gru: sup_ultima − refuerzo | +34.7 | [+29.4, +39.9] | primero mejor |
| gru: sup_todas − sup_ultima | +25.5 | [+24.1, +27.0] | primero mejor |
| tinygpt: sup_ultima − refuerzo | +26.9 | [+23.9, +30.8] | primero mejor |
| tinygpt: sup_todas − sup_ultima | +20.0 | [+18.6, +21.5] | primero mejor |
| mlp (sup_ultima): composicional − misma (verbo/objeto) | -3.6 | [-4.7, -2.4] | penalización demostrable |
| mlp (sup_todas): composicional − misma (verbo/objeto) | -8.7 | [-10.4, -7.2] | penalización demostrable |
| gru (sup_ultima): composicional − misma (verbo/objeto) | +0.4 | [-0.3, +1.3] | sin diferencia demostrable |
| gru (sup_todas): composicional − misma (verbo/objeto) | -1.3 | [-2.9, +0.3] | sin diferencia demostrable |
| tinygpt (sup_ultima): composicional − misma (verbo/objeto) | +0.8 | [+0.2, +1.5] | mejora |
| tinygpt (sup_todas): composicional − misma (verbo/objeto) | -0.9 | [-2.6, +0.8] | sin diferencia demostrable |

## Contexto 16, 50000 decisiones

| Arquitectura | Modo | Misma: acierto | bits | Misma: verbo/objeto | Composicional: par reservado | Otra gramática | s/corrida |
|---|---|---|---|---|---|---|---|
| mlp | sup_ultima | 85.7 ± 0.5 % | 0.50 ± 0.02 | 79.4 ± 1.5 % | 72.8 ± 2.8 % | 29.7 ± 0.9 % | 18.5 ± 0.7 |
| gru | sup_ultima | 85.8 ± 0.5 % | 0.47 ± 0.01 | 79.7 ± 1.7 % | 76.7 ± 2.3 % | 33.6 ± 1.3 % | 16.1 ± 0.5 |
| tinygpt | sup_ultima | 82.3 ± 0.8 % | 0.72 ± 0.04 | 75.5 ± 2.2 % | 72.3 ± 2.6 % | 32.6 ± 1.5 % | 22.1 ± 0.6 |
| mlp | sup_todas | 85.5 ± 0.6 % | 0.50 ± 0.02 | 78.8 ± 0.9 % | 72.0 ± 1.9 % | 29.7 ± 1.2 % | 18.4 ± 0.4 |
| gru | sup_todas | 86.1 ± 0.3 % | 0.44 ± 0.01 | 80.0 ± 0.9 % | 74.2 ± 2.8 % | 33.5 ± 1.8 % | 15.3 ± 0.2 |
| tinygpt | sup_todas | 85.9 ± 0.6 % | 0.47 ± 0.01 | 79.6 ± 1.4 % | 73.1 ± 2.2 % | 30.3 ± 2.3 % | 21.9 ± 0.9 |
| mlp | refuerzo | 36.0 ± 8.2 % | 18.18 ± 7.79 | 18.7 ± 10.2 % | 19.5 ± 10.8 % | 27.3 ± 3.9 % | 40.7 ± 1.7 |
| gru | refuerzo | 31.9 ± 6.1 % | 17.37 ± 5.21 | 16.1 ± 10.1 % | 15.9 ± 10.6 % | 27.1 ± 3.9 % | 35.3 ± 0.6 |
| tinygpt | refuerzo | 24.6 ± 3.9 % | 17.41 ± 5.32 | 5.3 ± 6.5 % | 5.6 ± 6.9 % | 23.3 ± 3.6 % | 46.3 ± 1.1 |
| n-grama con retroceso | (tabla del corpus de entrenamiento) | 85.5 ± 0.6 % | — | 78.7 ± 1.2 % | 71.4 ± 1.4 % | 31.6 ± 0.8 % | — |
| Constante (símbolo más frecuente) | — | 21.3 ± 0.5 % | — | — | — | — | — |

Diferencias pareadas en acierto «misma» (puntos porcentuales, IC 95 % por bootstrap sobre semillas):

| Comparación | Diferencia | IC 95 % | Lectura |
|---|---|---|---|
| GRU − MLP (sup_ultima) | +0.1 | [-0.1, +0.4] | sin diferencia demostrable |
| TinyGPT − MLP (sup_ultima) | -3.4 | [-3.8, -3.0] | primero peor |
| TinyGPT − GRU (sup_ultima) | -3.5 | [-3.8, -3.2] | primero peor |
| GRU − MLP (sup_todas) | +0.6 | [+0.4, +0.9] | primero mejor |
| TinyGPT − MLP (sup_todas) | +0.3 | [+0.0, +0.6] | primero mejor |
| TinyGPT − GRU (sup_todas) | -0.3 | [-0.6, -0.1] | primero peor |
| GRU − MLP (refuerzo) | -4.1 | [-9.9, +2.3] | sin diferencia demostrable |
| TinyGPT − MLP (refuerzo) | -11.4 | [-16.3, -5.8] | primero peor |
| TinyGPT − GRU (refuerzo) | -7.3 | [-11.8, -2.1] | primero peor |
| mlp: sup_ultima − refuerzo | +49.7 | [+45.4, +55.1] | primero mejor |
| mlp: sup_todas − sup_ultima | -0.2 | [-0.5, -0.1] | primero peor |
| gru: sup_ultima − refuerzo | +53.9 | [+50.4, +57.4] | primero mejor |
| gru: sup_todas − sup_ultima | +0.3 | [+0.1, +0.5] | primero mejor |
| tinygpt: sup_ultima − refuerzo | +57.7 | [+55.5, +59.7] | primero mejor |
| tinygpt: sup_todas − sup_ultima | +3.5 | [+3.1, +3.9] | primero mejor |
| mlp (sup_ultima): composicional − misma (verbo/objeto) | -6.6 | [-8.6, -4.5] | penalización demostrable |
| mlp (sup_todas): composicional − misma (verbo/objeto) | -6.8 | [-8.2, -5.3] | penalización demostrable |
| gru (sup_ultima): composicional − misma (verbo/objeto) | -3.1 | [-4.8, -1.4] | penalización demostrable |
| gru (sup_todas): composicional − misma (verbo/objeto) | -5.9 | [-7.7, -3.9] | penalización demostrable |
| tinygpt (sup_ultima): composicional − misma (verbo/objeto) | -3.2 | [-4.9, -1.5] | penalización demostrable |
| tinygpt (sup_todas): composicional − misma (verbo/objeto) | -6.6 | [-8.0, -4.9] | penalización demostrable |

Pasos saltados por gradiente no finito: 0. Tiempo total: 1804.2 s en 2 hilos. Detalle en `results.csv`.

> Nota: las filas «composicional − misma» se recalcularon desde `results.csv` (el resumen original tenía un error que las dejaba en 0; corregido en el código).
