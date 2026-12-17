# DRHEN Neural Architecture Lab — resumen

Réplicas: 2 (semillas 101–102). Episodios de entrenamiento: 300 (skill) / 1500 (lógicas y temporales). Evaluación congelada: 40 / 100 episodios por condición. Ventana de decisión: 40 ticks (skill) / 120 ticks (lógicas y temporales).

Valores: media ± desviación estándar entre semillas. Los pulsos, las operaciones y la latencia se miden en la evaluación limpia, en tiempo simulado. Operaciones = eventos sinápticos (sumas) en los cerebros de pulsos y multiplicaciones-acumulación (MAC) en los controles sin pulsos.

## Arquitecturas

| Nombre | Mecanismos |
|---|---|
| `readout_reservoir` | Red de pulsos fija (reservorio) + capa de lectura entrenada sobre los pulsos de todas las neuronas |

## navigate (skill)

| Arquitectura | Eval limpia | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|
| `readout_reservoir` | 100.0 % ± 0.0 | 56.1 | 2676 | 6.1 | 50 (2/2) | 4620 |

## collect_return (skill)

| Arquitectura | Eval limpia | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|
| `readout_reservoir` | 91.3 % ± 8.8 | 108.2 | 4807 | 3.6 | 54 (2/2) | 4620 |

## and (logic)

Mejor política constante: 75.0 %.

| Arquitectura | Eval limpia | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|
| `readout_reservoir` | 89.0 % ± 15.6 | 203.4 | 7837 | 8.6 | 58 (2/2) | 4072 |

## xor (logic)

Mejor política constante: 50.0 %.

| Arquitectura | Eval limpia | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|
| `readout_reservoir` | 49.5 % ± 6.4 | 204.5 | 7872 | 8.1 | 1020 (1/2) | 4072 |

## xor_and (logic)

Mejor política constante: 75.0 %.

| Arquitectura | Eval limpia | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|
| `readout_reservoir` | 75.0 % ± 12.7 | 279.3 | 10986 | 5.7 | 128 (2/2) | 4142 |

## temporal_order (temporal)

Mejor política constante: 50.0 %.

| Arquitectura | Eval limpia | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|
| `readout_reservoir` | 55.5 % ± 7.8 | 294.2 | 11807 | 6.6 | nunca | 4214 |

## temporal_interval (temporal)

Mejor política constante: 50.0 %.

| Arquitectura | Eval limpia | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|
| `readout_reservoir` | 51.0 % ± 2.8 | 803.5 | 28851 | 4.1 | nunca | 4214 |

## Lectura

- Un intervalo de confianza que cruza 0 significa que con estas semillas no hay diferencia demostrada.
- En las tareas temporales todas las arquitecturas de pulsos reciben el mismo patrón ya formado; el codificador no interviene y la diferencia proviene de la red (retardos) y del decodificador.
- Las observaciones de SkillWorld son binarias: ahí los codificadores binario y de latencia producen el mismo tren de pulsos.
- `no_output_fraction` alto indica decisiones tomadas al azar por falta de pulsos de salida.

Tiempo total: 36.8 s (ver timing.csv).
