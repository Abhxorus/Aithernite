# Informe del Laboratorio de Agente con Memoria — D.R.H.E.N.

Generado: 2026-11-26 20:18:10  ·  filas: 216  ·  sueños: 18  ·  excepciones: 0

## 1. Entorno
- Modelo: `qwen2.5:7b` (http://127.0.0.1:11434/v1) · temperatura 0.2 · max_tokens 1200
- Sandbox: local · Sistema: Windows-11-10.0.26200-SP0 · Python 3.12.10 · GPU: NVIDIA GeForce RTX 4060 Laptop GPU, 8188 MiB, 5158 MiB, 621.01
- Diseño: semillas [1, 2, 3] · condiciones ['C0', 'C1', 'C5', 'C6'] · 5 tareas/ciclo · sondeos en ciclos [2] · deriva del mundo en ciclo None · máx. 5 turnos

## 2. Diagnóstico automático
- **Revisión estática:** 26 intentos de código rechazados antes de ejecutarse: 24 por errores de sintaxis del modelo, 2 por imports o nombres no permitidos.
- **Velocidad medida:** ~45.9 tokens/s de generación (mediana). Si es < 8, el modelo probablemente se desborda a RAM del sistema: elige uno más pequeño.

## 3. Flujo de trabajo (aprendiendo)
| Condición | n | Éxito | 1.er intento | Turnos | Turnos (éxitos) | Tokens gen. | Tokens prompt | s modelo | Contexto (car.) |
|---|---|---|---|---|---|---|---|---|---|
| C0 sin memoria | 30 | 50% | 0% | 4.17 | 3.33 | 657 | 4586 | 14.6 | 0 |
| C1 solo apuntes | 30 | 60% | 0% | 3.77 | 2.94 | 660 | 4649 | 14.3 | 341 |
| C5 apuntes + expertos por regla | 30 | 57% | 7% | 3.60 | 2.53 | 640 | 4466 | 13.8 | 346 |
| C6 solo expertos por regla | 30 | 50% | 0% | 4.03 | 3.07 | 636 | 4620 | 13.8 | 121 |

Diferencias pareadas en **acierto al primer intento** (a − b, IC 95 % por bootstrap sobre parejas semilla×tarea):

| Comparación | parejas | diferencia | IC 95 % | a mejor / peor | Lectura |
|---|---|---|---|---|---|
| C1 − C0 | 30 | +0.000 | [+0.000, +0.000] | 0 / 0 | sin diferencia demostrable |
| C5 − C0 | 30 | +0.067 | [+0.000, +0.167] | 2 / 0 | sin diferencia demostrable |
| C6 − C0 | 30 | +0.000 | [+0.000, +0.000] | 0 / 0 | sin diferencia demostrable |
| C5 − C1 | 30 | +0.067 | [+0.000, +0.167] | 2 / 0 | sin diferencia demostrable |
| C6 − C1 | 30 | +0.000 | [+0.000, +0.000] | 0 / 0 | sin diferencia demostrable |

Con modelos pequeños el acierto al primer intento suele ser 0 en todas las condiciones; por eso también se comparan el **éxito final** y los **intentos** (negativo = menos intentos):

| Métrica | Comparación | parejas | diferencia | IC 95 % | Lectura |
|---|---|---|---|---|---|
| éxito final | C1 − C0 | 30 | +0.100 | [-0.133, +0.333] | sin diferencia demostrable |
| éxito final | C5 − C0 | 30 | +0.067 | [-0.133, +0.267] | sin diferencia demostrable |
| éxito final | C6 − C0 | 30 | +0.000 | [-0.133, +0.133] | sin diferencia demostrable |
| éxito final | C5 − C1 | 30 | -0.033 | [-0.200, +0.133] | sin diferencia demostrable |
| éxito final | C6 − C1 | 30 | -0.100 | [-0.333, +0.133] | sin diferencia demostrable |
| intentos | C1 − C0 | 30 | -0.367 | [-0.900, +0.133] | sin diferencia demostrable |
| intentos | C5 − C0 | 30 | -0.533 | [-1.033, +0.000] | sin diferencia demostrable |
| intentos | C6 − C0 | 30 | -0.100 | [-0.433, +0.233] | sin diferencia demostrable |
| intentos | C5 − C1 | 30 | -0.167 | [-0.533, +0.200] | sin diferencia demostrable |
| intentos | C6 − C1 | 30 | +0.267 | [-0.267, +0.833] | sin diferencia demostrable |

## 4. Memoria sobre tareas vistas (sin aprender)
Acierto al primer intento (éxito final entre paréntesis) según el ciclo en que se midió. El primer sondeo = corto plazo, el último = largo plazo.

| Condición | ciclo 2 |
|---|---|
| C0 | 0% (42%) |
| C1 | 8% (58%) |
| C5 | 25% (25%) |
| C6 | 17% (50%) |

| Comparación | parejas | diferencia | IC 95 % | Lectura |
|---|---|---|---|---|
| C1 − C0 | 12 | +0.083 | [+0.000, +0.250] | sin diferencia demostrable |
| C5 − C0 | 12 | +0.250 | [+0.000, +0.500] | sin diferencia demostrable |
| C6 − C0 | 12 | +0.167 | [+0.000, +0.417] | sin diferencia demostrable |
| C5 − C1 | 12 | +0.167 | [+0.000, +0.417] | sin diferencia demostrable |
| C6 − C1 | 12 | +0.083 | [+0.000, +0.250] | sin diferencia demostrable |

## 5. Transferencia a plantillas nunca vistas (sin aprender)
Acierto al primer intento (éxito final entre paréntesis) según el ciclo en que se midió. El primer sondeo = corto plazo, el último = largo plazo.

| Condición | ciclo 2 |
|---|---|
| C0 | 0% (17%) |
| C1 | 0% (33%) |
| C5 | 0% (42%) |
| C6 | 0% (17%) |

| Comparación | parejas | diferencia | IC 95 % | Lectura |
|---|---|---|---|---|
| C1 − C0 | 12 | +0.000 | [+0.000, +0.000] | sin diferencia demostrable |
| C5 − C0 | 12 | +0.000 | [+0.000, +0.000] | sin diferencia demostrable |
| C6 − C0 | 12 | +0.000 | [+0.000, +0.000] | sin diferencia demostrable |
| C5 − C1 | 12 | +0.000 | [+0.000, +0.000] | sin diferencia demostrable |
| C6 − C1 | 12 | +0.000 | [+0.000, +0.000] | sin diferencia demostrable |

## 6. Acierto según la antigüedad de lo que se necesitaba recordar
| Condición | edad 0-1 ciclos | edad 2-3 ciclos | edad 4+ ciclos | regla nunca vista |
|---|---|---|---|---|
| C0 | 0% (n=9) | — | — | 0% (n=3) |
| C1 | 11% (n=9) | — | — | 0% (n=3) |
| C5 | 22% (n=9) | — | — | 33% (n=3) |
| C6 | 22% (n=9) | — | — | 0% (n=3) |

## 7. Sueño: coste y salud de los expertos
| Condición | sueños | apuntes consolidados | CPU total (s) | pared total (s) | refuerzos | fidelidad (expertos v1) o cobertura de reglas (v2) en la última auditoría |
|---|---|---|---|---|---|---|
| C1 | 6 | 0 | 0.00 | 0.00 | 0 | — |
| C5 | 6 | 31 | 0.00 | 0.01 | 0 | 98% (transferencia 72%) |
| C6 | 6 | 41 | 0.00 | 0.00 | 0 | 98% (transferencia 88%) |

El modelo grande estuvo ocioso durante los sueños (secuencial por diseño). Tiempo de modelo en tareas: 3273 s; CPU de consolidación: 0.00 s (0.00 % del tiempo de modelo).
Auditorías con fidelidad < 85 %: {'C6': 2, 'C5': 2}.
- C1 al final: 22 apuntes (10 verificados); expertos: {}; pistas descartadas por contraste: 0
- C5 al final: 19 apuntes (10 verificados); expertos: {'reglas': 8, 'tareas_registradas': 9, 'cambios_de_version': 0, 'universales': ['R2', 'R9']}; pistas descartadas por contraste: 0
- C6 al final: 26 apuntes (15 verificados); expertos: {'reglas': 8, 'tareas_registradas': 10, 'cambios_de_version': 0, 'universales': ['R1', 'R2', 'R9']}; pistas descartadas por contraste: 0

## 8. Tipos de fallo (tareas no resueltas)
| Condición | código_rechazado | funcional/base | reglas_sin_aprender |
|---|---|---|---|
| C0 | 4 | 1 | 27 |
| C1 | 2 | 2 | 21 |
| C5 | 1 | 1 | 27 |
| C6 | 2 | 1 | 28 |

Reglas que más quedan sin cumplirse: R2 ×44, R9 ×43, R1 ×36, R10 ×32, R12 ×30, R5 ×26

## 9. Lectura honesta
- Semillas: 3. Con pocas semillas y pocas tareas los intervalos son anchos: una «diferencia demostrable» exige que el IC no cruce 0.
- El mundo «Zafiro» es sintético y las reglas son pocas: los resultados no se generalizan a programación real sin más experimentos.
- Un acierto no implica que el modelo «entendió» la regla: puede haberla copiado del mensaje de fallo. Por eso se mide el primer intento.
