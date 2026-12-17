# Informe del Laboratorio de Agente con Memoria — D.R.H.E.N.

> ⚠️ **EJECUCIÓN SIMULADA.** Se usó un modelo falso (MockLLM) para probar la tubería. Los números NO dicen nada sobre memoria ni sobre modelos reales; solo demuestran que el laboratorio funciona de extremo a extremo.

Generado: 2026-11-12 22:37:15  ·  filas: 285  ·  sueños: 24  ·  excepciones: 0

## 1. Entorno
- Modelo: `mock` (mock) · temperatura 0.2 · max_tokens 1200
- Sandbox: local · Sistema: Linux-6.18.44-fc-v445-x86_64-with-glibc2.39 · Python 3.13.18 · GPU: nvidia-smi no encontrado
- Diseño: semillas [1] · condiciones ['C0', 'C1', 'C2', 'C3', 'C4'] · 5 tareas/ciclo · sondeos en ciclos [2, 4, 6] · deriva del mundo en ciclo 5 · máx. 5 turnos

## 2. Diagnóstico automático
- Sin problemas técnicos detectados por las comprobaciones automáticas.

## 3. Flujo de trabajo (aprendiendo)
| Condición | n | Éxito | 1.er intento | Turnos | Turnos (éxitos) | Tokens gen. | Tokens prompt | s modelo | Contexto (car.) |
|---|---|---|---|---|---|---|---|---|---|
| C0 sin memoria | 30 | 53% | 0% | 3.83 | 2.81 | 4680 | 9542 | 0.0 | 0 |
| C1 solo apuntes | 30 | 70% | 27% | 3.07 | 2.24 | 3739 | 7198 | 0.0 | 374 |
| C2 solo expertos | 30 | 83% | 13% | 2.73 | 2.28 | 3334 | 5342 | 0.0 | 220 |
| C3 apuntes + expertos con contraste | 30 | 93% | 30% | 2.33 | 2.14 | 2845 | 4162 | 0.0 | 490 |
| C4 expertos placebo | 30 | 83% | 20% | 2.57 | 2.08 | 3131 | 4907 | 0.0 | 215 |

Diferencias pareadas en **acierto al primer intento** (a − b, IC 95 % por bootstrap sobre parejas semilla×tarea):

| Comparación | parejas | diferencia | IC 95 % | a mejor / peor | Lectura |
|---|---|---|---|---|---|
| C1 − C0 | 30 | +0.267 | [+0.100, +0.433] | 8 / 0 | a mejor que b |
| C2 − C0 | 30 | +0.133 | [+0.033, +0.267] | 4 / 0 | a mejor que b |
| C3 − C0 | 30 | +0.300 | [+0.133, +0.467] | 9 / 0 | a mejor que b |
| C3 − C1 | 30 | +0.033 | [-0.167, +0.233] | 5 / 4 | sin diferencia demostrable |
| C3 − C2 | 30 | +0.167 | [-0.033, +0.367] | 7 / 2 | sin diferencia demostrable |
| C2 − C4 | 30 | -0.067 | [-0.233, +0.067] | 2 / 4 | sin diferencia demostrable |

## 4. Memoria sobre tareas vistas (sin aprender)
Acierto al primer intento (éxito final entre paréntesis) según el ciclo en que se midió. El primer sondeo = corto plazo, el último = largo plazo.

| Condición | ciclo 2 | ciclo 4 | ciclo 6 |
|---|---|---|---|
| C0 | 0% (40%) | 0% (60%) | 0% (60%) |
| C1 | 20% (80%) | 40% (100%) | 40% (100%) |
| C2 | 40% (100%) | 0% (100%) | 20% (100%) |
| C3 | 20% (100%) | 60% (80%) | 100% (100%) |
| C4 | 20% (100%) | 0% (100%) | 0% (100%) |

| Comparación | parejas | diferencia | IC 95 % | Lectura |
|---|---|---|---|---|
| C1 − C0 | 15 | +0.333 | [+0.133, +0.600] | a mejor que b |
| C2 − C0 | 15 | +0.200 | [+0.000, +0.400] | sin diferencia demostrable |
| C3 − C0 | 15 | +0.600 | [+0.333, +0.867] | a mejor que b |
| C3 − C1 | 15 | +0.267 | [+0.067, +0.467] | a mejor que b |
| C3 − C2 | 15 | +0.400 | [+0.067, +0.667] | a mejor que b |
| C2 − C4 | 15 | +0.133 | [+0.000, +0.333] | sin diferencia demostrable |

## 5. Transferencia a plantillas nunca vistas (sin aprender)
Acierto al primer intento (éxito final entre paréntesis) según el ciclo en que se midió. El primer sondeo = corto plazo, el último = largo plazo.

| Condición | ciclo 2 | ciclo 4 | ciclo 6 |
|---|---|---|---|
| C0 | 0% (25%) | 0% (50%) | 0% (0%) |
| C1 | 0% (25%) | 0% (50%) | 25% (50%) |
| C2 | 0% (75%) | 0% (50%) | 0% (75%) |
| C3 | 0% (75%) | 0% (50%) | 0% (75%) |
| C4 | 0% (50%) | 0% (25%) | 0% (75%) |

| Comparación | parejas | diferencia | IC 95 % | Lectura |
|---|---|---|---|---|
| C1 − C0 | 12 | +0.083 | [+0.000, +0.250] | sin diferencia demostrable |
| C2 − C0 | 12 | +0.000 | [+0.000, +0.000] | sin diferencia demostrable |
| C3 − C0 | 12 | +0.000 | [+0.000, +0.000] | sin diferencia demostrable |
| C3 − C1 | 12 | -0.083 | [-0.250, +0.000] | sin diferencia demostrable |
| C3 − C2 | 12 | +0.000 | [+0.000, +0.000] | sin diferencia demostrable |
| C2 − C4 | 12 | +0.000 | [+0.000, +0.000] | sin diferencia demostrable |

## 6. Acierto según la antigüedad de lo que se necesitaba recordar
| Condición | edad 0-1 ciclos | edad 2-3 ciclos | edad 4+ ciclos | regla nunca vista |
|---|---|---|---|---|
| C0 | 0% (n=4) | 0% (n=5) | 0% (n=5) | 0% (n=1) |
| C1 | 25% (n=4) | 40% (n=5) | 40% (n=5) | 0% (n=1) |
| C2 | 50% (n=4) | 0% (n=5) | 20% (n=5) | 0% (n=1) |
| C3 | 25% (n=4) | 60% (n=5) | 100% (n=5) | 0% (n=1) |
| C4 | 25% (n=4) | 0% (n=5) | 0% (n=5) | 0% (n=1) |

## 7. Sueño: coste y salud de los expertos
| Condición | sueños | apuntes consolidados | CPU total (s) | pared total (s) | refuerzos | fidelidad media última auditoría |
|---|---|---|---|---|---|---|
| C1 | 6 | 0 | 0.00 | 0.00 | 0 | — |
| C2 | 6 | 35 | 0.03 | 0.03 | 31 | 28% |
| C3 | 6 | 36 | 0.03 | 0.03 | 34 | 31% |
| C4 | 6 | 33 | 0.02 | 0.02 | 0 | 38% |

El modelo grande estuvo ocioso durante los sueños (secuencial por diseño). Tiempo de modelo en tareas: 8 s; CPU de consolidación: 0.09 s (1.04 % del tiempo de modelo).
Auditorías con fidelidad < 85 %: {'C2': 31, 'C3': 34, 'C4': 28}.
- C1 al final: 44 apuntes (27 verificados); expertos: {}; pistas descartadas por contraste: 0
- C2 al final: 41 apuntes (35 verificados); expertos: {'botones': {'fragmentos': 1, 'pistas': 4, 'congelados': 0}, 'avisos': {'fragmentos': 1, 'pistas': 4, 'congelados': 0}, 'formato': {'fragmentos': 1, 'pistas': 5, 'congelados': 0}, 'general': {'fragmentos': 1, 'pistas': 3, 'congelados': 0}, 'formularios': {'fragmentos': 1, 'pistas': 5, 'congelados': 0}, 'tarjetas': {'fragmentos': 1, 'pistas': 5, 'congelados': 0}, 'listas': {'fragmentos': 1, 'pistas': 4, 'congelados': 0}, 'enlaces': {'fragmentos': 1, 'pistas': 4, 'congelados': 0}}; pistas descartadas por contraste: 0
- C3 al final: 39 apuntes (36 verificados); expertos: {'tarjetas': {'fragmentos': 1, 'pistas': 7, 'congelados': 0}, 'avisos': {'fragmentos': 1, 'pistas': 3, 'congelados': 0}, 'formularios': {'fragmentos': 1, 'pistas': 4, 'congelados': 0}, 'general': {'fragmentos': 1, 'pistas': 4, 'congelados': 0}, 'listas': {'fragmentos': 1, 'pistas': 5, 'congelados': 0}, 'formato': {'fragmentos': 1, 'pistas': 4, 'congelados': 0}, 'botones': {'fragmentos': 1, 'pistas': 2, 'congelados': 0}, 'enlaces': {'fragmentos': 1, 'pistas': 4, 'congelados': 0}}; pistas descartadas por contraste: 0
- C4 al final: 40 apuntes (33 verificados); expertos: {'botones': {'fragmentos': 1, 'pistas': 4, 'congelados': 0}, 'formato': {'fragmentos': 1, 'pistas': 5, 'congelados': 0}, 'general': {'fragmentos': 1, 'pistas': 5, 'congelados': 0}, 'tarjetas': {'fragmentos': 1, 'pistas': 6, 'congelados': 0}, 'formularios': {'fragmentos': 1, 'pistas': 5, 'congelados': 0}, 'listas': {'fragmentos': 1, 'pistas': 5, 'congelados': 0}, 'avisos': {'fragmentos': 1, 'pistas': 1, 'congelados': 0}, 'enlaces': {'fragmentos': 1, 'pistas': 2, 'congelados': 0}}; pistas descartadas por contraste: 0

## 8. Tipos de fallo (tareas no resueltas)
| Condición | reglas_sin_aprender |
|---|---|
| C0 | 30 |
| C1 | 17 |
| C2 | 9 |
| C3 | 7 |
| C4 | 11 |

Reglas que más quedan sin cumplirse: R9 ×32, R1 ×23, R2 ×21, R7 ×13, R5 ×12, R3 ×9

## 9. Lectura honesta
- Semillas: 1. Con pocas semillas y pocas tareas los intervalos son anchos: una «diferencia demostrable» exige que el IC no cruce 0.
- C2 no se distingue del placebo C4: con estos datos NO se puede afirmar que el contenido de los expertos aporte algo.
- Esta ejecución es simulada: ignora todas las conclusiones de memoria.
- El mundo «Zafiro» es sintético y las reglas son pocas: los resultados no se generalizan a programación real sin más experimentos.
- Un acierto no implica que el modelo «entendió» la regla: puede haberla copiado del mensaje de fallo. Por eso se mide el primer intento.
