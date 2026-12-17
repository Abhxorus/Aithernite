# DRHEN Neural Architecture Lab — resumen

Réplicas: 2 (semillas 101–102). Episodios de entrenamiento: 300 (skill) / 1500 (lógicas y temporales). Evaluación congelada: 40 / 100 episodios por condición. Ventana de decisión: 40 ticks (skill) / 120 ticks (lógicas y temporales).

Valores: media ± desviación estándar entre semillas. Los pulsos, las operaciones y la latencia se miden en la evaluación limpia, en tiempo simulado. Operaciones = eventos sinápticos (sumas) en los cerebros de pulsos y multiplicaciones-acumulación (MAC) en los controles sin pulsos.

## Arquitecturas

| Nombre | Mecanismos |
|---|---|
| `delays_only` | Ablación: baseline con los retardos de temporal_pulse |

## navigate (skill)

| Arquitectura | Eval limpia | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|
| `delays_only` | 100.0 % ± 0.0 | 42.7 | 1639 | 9.4 | 72 (2/2) | 4620 |

## collect_return (skill)

| Arquitectura | Eval limpia | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|
| `delays_only` | 80.0 % ± 3.5 | 43.4 | 2367 | 10.2 | 160 (2/2) | 4620 |

## and (logic)

Mejor política constante: 75.0 %.

| Arquitectura | Eval limpia | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|
| `delays_only` | 74.5 % ± 4.9 | 103.8 | 4817 | 21.3 | 571 (2/2) | 4072 |

## xor (logic)

Mejor política constante: 50.0 %.

| Arquitectura | Eval limpia | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|
| `delays_only` | 60.5 % ± 7.8 | 69.6 | 3794 | 19.8 | nunca | 4072 |

## xor_and (logic)

Mejor política constante: 75.0 %.

| Arquitectura | Eval limpia | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|
| `delays_only` | 67.0 % ± 5.7 | 112.6 | 6033 | 21.0 | nunca | 4142 |

## temporal_order (temporal)

Mejor política constante: 50.0 %.

| Arquitectura | Eval limpia | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|
| `delays_only` | 79.5 % ± 4.9 | 101.2 | 6095 | 18.9 | 773 (2/2) | 4214 |

## temporal_interval (temporal)

Mejor política constante: 50.0 %.

| Arquitectura | Eval limpia | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|
| `delays_only` | 63.0 % ± 5.7 | 229.7 | 13415 | 19.1 | 1464 (1/2) | 4214 |

## Lectura

- Un intervalo de confianza que cruza 0 significa que con estas semillas no hay diferencia demostrada.
- En las tareas temporales todas las arquitecturas de pulsos reciben el mismo patrón ya formado; el codificador no interviene y la diferencia proviene de la red (retardos) y del decodificador.
- Las observaciones de SkillWorld son binarias: ahí los codificadores binario y de latencia producen el mismo tren de pulsos.
- `no_output_fraction` alto indica decisiones tomadas al azar por falta de pulsos de salida.

Tiempo total: 39.5 s (ver timing.csv).
