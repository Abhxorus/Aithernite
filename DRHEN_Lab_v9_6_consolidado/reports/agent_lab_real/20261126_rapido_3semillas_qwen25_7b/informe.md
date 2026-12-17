# Informe del Laboratorio de Agente con Memoria — D.R.H.E.N.

Generado: 2026-11-26 18:22:09  ·  filas: 144  ·  sueños: 12  ·  excepciones: 0

## 1. Entorno
- Modelo: `qwen2.5:7b` (http://127.0.0.1:11434/v1) · temperatura 0.2 · max_tokens 1200
- Sandbox: local · Sistema: Windows-11-10.0.26200-SP0 · Python 3.12.10 · GPU: NVIDIA GeForce RTX 4060 Laptop GPU, 8188 MiB, 5151 MiB, 621.01
- Diseño: semillas [1, 2, 3] · condiciones ['C0', 'C1', 'C3'] · 5 tareas/ciclo · sondeos en ciclos [2] · deriva del mundo en ciclo None · máx. 5 turnos

## 2. Diagnóstico automático
- **Revisión estática:** 22 intentos de código rechazados antes de ejecutarse: 22 por errores de sintaxis del modelo, 0 por imports o nombres no permitidos.
- **Velocidad medida:** ~46.1 tokens/s de generación (mediana). Si es < 8, el modelo probablemente se desborda a RAM del sistema: elige uno más pequeño.

## 3. Flujo de trabajo (aprendiendo)
| Condición | n | Éxito | 1.er intento | Turnos | Turnos (éxitos) | Tokens gen. | Tokens prompt | s modelo | Contexto (car.) |
|---|---|---|---|---|---|---|---|---|---|
| C0 sin memoria | 30 | 40% | 0% | 4.10 | 2.83 | 650 | 4484 | 14.1 | 0 |
| C1 solo apuntes | 30 | 67% | 0% | 3.87 | 3.30 | 670 | 4568 | 14.5 | 341 |
| C3 apuntes + expertos con contraste | 30 | 57% | 7% | 3.70 | 2.71 | 671 | 4590 | 14.6 | 384 |

Diferencias pareadas en **acierto al primer intento** (a − b, IC 95 % por bootstrap sobre parejas semilla×tarea):

| Comparación | parejas | diferencia | IC 95 % | a mejor / peor | Lectura |
|---|---|---|---|---|---|
| C1 − C0 | 30 | +0.000 | [+0.000, +0.000] | 0 / 0 | sin diferencia demostrable |
| C3 − C0 | 30 | +0.067 | [+0.000, +0.167] | 2 / 0 | sin diferencia demostrable |
| C3 − C1 | 30 | +0.067 | [+0.000, +0.167] | 2 / 0 | sin diferencia demostrable |

Con modelos pequeños el acierto al primer intento suele ser 0 en todas las condiciones; por eso también se comparan el **éxito final** y los **intentos** (negativo = menos intentos):

| Métrica | Comparación | parejas | diferencia | IC 95 % | Lectura |
|---|---|---|---|---|---|
| éxito final | C1 − C0 | 30 | +0.267 | [+0.067, +0.467] | a mejor que b |
| éxito final | C3 − C0 | 30 | +0.167 | [+0.000, +0.367] | sin diferencia demostrable |
| éxito final | C3 − C1 | 30 | -0.100 | [-0.300, +0.100] | sin diferencia demostrable |
| intentos | C1 − C0 | 30 | -0.200 | [-0.700, +0.300] | sin diferencia demostrable |
| intentos | C3 − C0 | 30 | -0.333 | [-0.867, +0.233] | sin diferencia demostrable |
| intentos | C3 − C1 | 30 | -0.133 | [-0.533, +0.233] | sin diferencia demostrable |

## 4. Memoria sobre tareas vistas (sin aprender)
Acierto al primer intento (éxito final entre paréntesis) según el ciclo en que se midió. El primer sondeo = corto plazo, el último = largo plazo.

| Condición | ciclo 2 |
|---|---|
| C0 | 0% (50%) |
| C1 | 0% (42%) |
| C3 | 17% (42%) |

| Comparación | parejas | diferencia | IC 95 % | Lectura |
|---|---|---|---|---|
| C1 − C0 | 12 | +0.000 | [+0.000, +0.000] | sin diferencia demostrable |
| C3 − C0 | 12 | +0.167 | [+0.000, +0.417] | sin diferencia demostrable |
| C3 − C1 | 12 | +0.167 | [+0.000, +0.417] | sin diferencia demostrable |

## 5. Transferencia a plantillas nunca vistas (sin aprender)
Acierto al primer intento (éxito final entre paréntesis) según el ciclo en que se midió. El primer sondeo = corto plazo, el último = largo plazo.

| Condición | ciclo 2 |
|---|---|
| C0 | 0% (67%) |
| C1 | 0% (83%) |
| C3 | 0% (67%) |

| Comparación | parejas | diferencia | IC 95 % | Lectura |
|---|---|---|---|---|
| C1 − C0 | 6 | +0.000 | [+0.000, +0.000] | sin diferencia demostrable |
| C3 − C0 | 6 | +0.000 | [+0.000, +0.000] | sin diferencia demostrable |
| C3 − C1 | 6 | +0.000 | [+0.000, +0.000] | sin diferencia demostrable |

## 6. Acierto según la antigüedad de lo que se necesitaba recordar
| Condición | edad 0-1 ciclos | edad 2-3 ciclos | edad 4+ ciclos | regla nunca vista |
|---|---|---|---|---|
| C0 | 0% (n=9) | — | — | 0% (n=3) |
| C1 | 0% (n=9) | — | — | 0% (n=3) |
| C3 | 22% (n=9) | — | — | 0% (n=3) |

## 7. Sueño: coste y salud de los expertos
| Condición | sueños | apuntes consolidados | CPU total (s) | pared total (s) | refuerzos | fidelidad media última auditoría |
|---|---|---|---|---|---|---|
| C1 | 6 | 0 | 0.00 | 0.00 | 0 | — |
| C3 | 6 | 32 | 0.03 | 0.02 | 13 | 48% |

El modelo grande estuvo ocioso durante los sueños (secuencial por diseño). Tiempo de modelo en tareas: 2098 s; CPU de consolidación: 0.03 s (0.00 % del tiempo de modelo).
Auditorías con fidelidad < 85 %: {'C3': 13}.
- C1 al final: 22 apuntes (15 verificados); expertos: {}; pistas descartadas por contraste: 0
- C3 al final: 19 apuntes (11 verificados); expertos: {'botones': {'fragmentos': 1, 'pistas': 4, 'congelados': 0}, 'formularios': {'fragmentos': 1, 'pistas': 3, 'congelados': 0}, 'enlaces': {'fragmentos': 1, 'pistas': 1, 'congelados': 0}, 'listas': {'fragmentos': 1, 'pistas': 3, 'congelados': 0}}; pistas descartadas por contraste: 0

## 8. Tipos de fallo (tareas no resueltas)
| Condición | código_rechazado | funcional/base | reglas_sin_aprender |
|---|---|---|---|
| C0 | 6 | 1 | 19 |
| C1 | 1 | 0 | 17 |
| C3 | 1 | 3 | 18 |

Reglas que más quedan sin cumplirse: R2 ×30, R10 ×22, R9 ×20, R1 ×15, R12 ×6, R3 ×5

## 9. Lectura honesta
- Semillas: 3. Con pocas semillas y pocas tareas los intervalos son anchos: una «diferencia demostrable» exige que el IC no cruce 0.
- El mundo «Zafiro» es sintético y las reglas son pocas: los resultados no se generalizan a programación real sin más experimentos.
- Un acierto no implica que el modelo «entendió» la regla: puede haberla copiado del mensaje de fallo. Por eso se mide el primer intento.
