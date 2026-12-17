# DRHEN Neural Architecture Lab — resumen

Réplicas: 2 (semillas 101–102). Episodios de entrenamiento: 300 (skill) / 1500 (lógicas y temporales). Evaluación congelada: 40 / 100 episodios por condición. Ventana de decisión: 40 ticks (skill) / 120 ticks (lógicas y temporales).

Valores: media ± desviación estándar entre semillas. Los pulsos, las operaciones y la latencia se miden en la evaluación limpia, en tiempo simulado. Operaciones = eventos sinápticos (sumas) en los cerebros de pulsos y multiplicaciones-acumulación (MAC) en los controles sin pulsos.

## Arquitecturas

| Nombre | Mecanismos |
|---|---|
| `baseline` | Frecuencia (Bernoulli) + conteo de spikes, retardo 1: cerebro DRHEN actual |

## navigate (skill)

| Arquitectura | Eval limpia | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|
| `baseline` | 98.8 % ± 1.8 | 37.1 | 1495 | 11.3 | 108 (2/2) | 4620 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):


## collect_return (skill)

| Arquitectura | Eval limpia | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|
| `baseline` | 77.5 % ± 3.5 | 47.4 | 2519 | 10.0 | 224 (2/2) | 4620 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):


## and (logic)

Mejor política constante: 75.0 %.

| Arquitectura | Eval limpia | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|
| `baseline` | 66.0 % ± 1.4 | 95.4 | 4555 | 23.3 | 652 (2/2) | 4072 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):


## xor (logic)

Mejor política constante: 50.0 %.

| Arquitectura | Eval limpia | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|
| `baseline` | 61.5 % ± 4.9 | 89.0 | 4388 | 20.2 | 990 (1/2) | 4072 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):


## xor_and (logic)

Mejor política constante: 75.0 %.

| Arquitectura | Eval limpia | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|
| `baseline` | 62.0 % ± 11.3 | 97.0 | 5702 | 25.2 | 1249 (1/2) | 4142 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):


## temporal_order (temporal)

Mejor política constante: 50.0 %.

| Arquitectura | Eval limpia | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|
| `baseline` | 64.0 % ± 2.8 | 106.6 | 6293 | 32.4 | 1156 (1/2) | 4214 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):


## temporal_interval (temporal)

Mejor política constante: 50.0 %.

| Arquitectura | Eval limpia | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|
| `baseline` | 62.5 % ± 13.4 | 270.7 | 14540 | 21.3 | 1414 (1/2) | 4214 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):


## Lectura

- Un intervalo de confianza que cruza 0 significa que con estas semillas no hay diferencia demostrada.
- En las tareas temporales todas las arquitecturas de pulsos reciben el mismo patrón ya formado; el codificador no interviene y la diferencia proviene de la red (retardos) y del decodificador.
- Las observaciones de SkillWorld son binarias: ahí los codificadores binario y de latencia producen el mismo tren de pulsos.
- `no_output_fraction` alto indica decisiones tomadas al azar por falta de pulsos de salida.

Tiempo total: 37.6 s (ver timing.csv).
