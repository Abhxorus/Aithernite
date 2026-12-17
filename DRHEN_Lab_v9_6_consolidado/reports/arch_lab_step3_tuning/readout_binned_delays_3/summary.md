# DRHEN Neural Architecture Lab — resumen

Réplicas: 4 (semillas 101–104). Episodios de entrenamiento: 300 (skill) / 1500 (lógicas y temporales). Evaluación congelada: 40 / 100 episodios por condición. Ventana de decisión: 40 ticks (skill) / 120 ticks (lógicas y temporales).

Valores: media ± desviación estándar entre semillas. Los pulsos, las operaciones y la latencia se miden en la evaluación limpia, en tiempo simulado. Operaciones = eventos sinápticos (sumas) en los cerebros de pulsos y multiplicaciones-acumulación (MAC) en los controles sin pulsos.

## Arquitecturas

| Nombre | Mecanismos |
|---|---|
| `readout_binned_delays` | Red de pulsos que aprende + capa de lectura entrenada por tramos de la ventana + retardos 1-4 / 1-8 / 1-4 |

## temporal_order (temporal)

Mejor política constante: 50.0 %.

| Arquitectura | Eval limpia | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|
| `readout_binned_delays` | 100.0 % ± 0.0 | 102.5 | 7535 | 20.0 | 198 (4/4) | 4220 |

## temporal_interval (temporal)

Mejor política constante: 50.0 %.

| Arquitectura | Eval limpia | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|
| `readout_binned_delays` | 80.3 % ± 21.6 | 223.6 | 14444 | 16.7 | 233 (4/4) | 4220 |

## xor (logic)

Mejor política constante: 50.0 %.

| Arquitectura | Eval limpia | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|
| `readout_binned_delays` | 100.0 % ± 0.0 | 74.8 | 5364 | 19.0 | 167 (4/4) | 4074 |

## xor_and (logic)

Mejor política constante: 75.0 %.

| Arquitectura | Eval limpia | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|
| `readout_binned_delays` | 95.5 % ± 3.7 | 102.6 | 7182 | 21.7 | 151 (4/4) | 4148 |

## collect_return (skill)

| Arquitectura | Eval limpia | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|
| `readout_binned_delays` | 89.4 % ± 5.5 | 41.9 | 5217 | 9.2 | 194 (4/4) | 4628 |

## Lectura

- Un intervalo de confianza que cruza 0 significa que con estas semillas no hay diferencia demostrada.
- En las tareas temporales todas las arquitecturas de pulsos reciben el mismo patrón ya formado; el codificador no interviene y la diferencia proviene de la red (retardos) y del decodificador.
- Las observaciones de SkillWorld son binarias: ahí los codificadores binario y de latencia producen el mismo tren de pulsos.
- `no_output_fraction` alto indica decisiones tomadas al azar por falta de pulsos de salida.

Tiempo total: 68.7 s (ver timing.csv).
