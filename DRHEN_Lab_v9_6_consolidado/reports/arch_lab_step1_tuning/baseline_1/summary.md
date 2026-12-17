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
| `baseline` | 100.0 % ± 0.0 | 62.4 | 2121 | 8.3 | 74 (2/2) | 4620 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):


## collect_return (skill)

| Arquitectura | Eval limpia | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|
| `baseline` | 85.0 % ± 3.5 | 71.5 | 3117 | 6.4 | 196 (2/2) | 4620 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):


## and (logic)

Mejor política constante: 75.0 %.

| Arquitectura | Eval limpia | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|
| `baseline` | 72.5 % ± 4.9 | 156.1 | 6206 | 12.6 | 590 (2/2) | 4072 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):


## xor (logic)

Mejor política constante: 50.0 %.

| Arquitectura | Eval limpia | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|
| `baseline` | 71.0 % ± 5.7 | 155.0 | 6151 | 17.7 | 640 (1/2) | 4072 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):


## xor_and (logic)

Mejor política constante: 75.0 %.

| Arquitectura | Eval limpia | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|
| `baseline` | 65.5 % ± 4.9 | 174.6 | 7751 | 13.1 | 1024 (2/2) | 4142 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):


## temporal_order (temporal)

Mejor política constante: 50.0 %.

| Arquitectura | Eval limpia | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|
| `baseline` | 79.5 % ± 0.7 | 195.3 | 8640 | 21.1 | 406 (2/2) | 4214 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):


## temporal_interval (temporal)

Mejor política constante: 50.0 %.

| Arquitectura | Eval limpia | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|
| `baseline` | 60.5 % ± 12.0 | 338.0 | 16370 | 14.9 | 1102 (1/2) | 4214 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):


## Lectura

- Un intervalo de confianza que cruza 0 significa que con estas semillas no hay diferencia demostrada.
- En las tareas temporales todas las arquitecturas de pulsos reciben el mismo patrón ya formado; el codificador no interviene y la diferencia proviene de la red (retardos) y del decodificador.
- Las observaciones de SkillWorld son binarias: ahí los codificadores binario y de latencia producen el mismo tren de pulsos.
- `no_output_fraction` alto indica decisiones tomadas al azar por falta de pulsos de salida.

Tiempo total: 38.3 s (ver timing.csv).
