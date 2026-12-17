# DRHEN Neural Architecture Lab — resumen

Réplicas: 20 (semillas 1–20). Episodios de entrenamiento: 300 (skill) / 1500 (lógicas y temporales). Evaluación congelada: 100 / 200 episodios por condición. Ventana de decisión: 40 ticks (skill) / 120 ticks (lógicas y temporales).

Valores: media ± desviación estándar entre semillas. Los pulsos, las operaciones y la latencia se miden en la evaluación limpia, en tiempo simulado. Operaciones = eventos sinápticos (sumas) en los cerebros de pulsos y multiplicaciones-acumulación (MAC) en los controles sin pulsos.

## Arquitecturas

| Nombre | Mecanismos |
|---|---|
| `readout_binned_delays` | Red de pulsos que aprende + capa de lectura entrenada por tramos de la ventana + retardos 1-4 / 1-8 / 1-4 |
| `stab_all` | readout_binned_delays + entropía + tasa de lectura y plasticidad de red decrecientes |

## temporal_interval (temporal)

Mejor política constante: 50.0 %.

| Arquitectura | Eval limpia | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|
| `readout_binned_delays` | 72.5 % ± 20.6 | 197.7 | 13785 | 20.7 | 450 (12/20) | 4264 |
| `stab_all` | 87.4 % ± 11.2 | 187.1 | 13440 | 18.5 | 356 (17/20) | 4264 |

## temporal_order (temporal)

Mejor política constante: 50.0 %.

| Arquitectura | Eval limpia | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|
| `readout_binned_delays` | 98.7 % ± 2.3 | 101.6 | 7531 | 19.2 | 175 (20/20) | 4264 |
| `stab_all` | 98.6 % ± 2.0 | 103.9 | 7610 | 18.8 | 186 (20/20) | 4264 |

## xor_and (logic)

Mejor política constante: 75.0 %.

| Arquitectura | Eval limpia | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|
| `readout_binned_delays` | 96.3 % ± 4.4 | 104.4 | 7259 | 23.6 | 114 (20/20) | 4193 |
| `stab_all` | 96.0 % ± 3.8 | 98.2 | 7078 | 22.1 | 129 (20/20) | 4193 |

## Lectura

- Un intervalo de confianza que cruza 0 significa que con estas semillas no hay diferencia demostrada.
- En las tareas temporales todas las arquitecturas de pulsos reciben el mismo patrón ya formado; el codificador no interviene y la diferencia proviene de la red (retardos) y del decodificador.
- Las observaciones de SkillWorld son binarias: ahí los codificadores binario y de latencia producen el mismo tren de pulsos.
- `no_output_fraction` alto indica decisiones tomadas al azar por falta de pulsos de salida.

Tiempo total: 457.1 s (ver timing.csv).
