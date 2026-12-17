# DRHEN Neural Architecture Lab — resumen

Réplicas: 20 (semillas 1–20). Episodios de entrenamiento: 300 (skill) / 1500 (lógicas y temporales). Evaluación congelada: 100 / 200 episodios por condición. Ventana de decisión: 40 ticks (skill) / 120 ticks (lógicas y temporales).

Valores: media ± desviación estándar entre semillas. Los pulsos, las operaciones y la latencia se miden en la evaluación limpia, en tiempo simulado. Operaciones = eventos sinápticos (sumas) en los cerebros de pulsos y multiplicaciones-acumulación (MAC) en los controles sin pulsos.

## Arquitecturas

| Nombre | Mecanismos |
|---|---|
| `eprop_sup_symmetric` | e-prop con error exacto contra la acción correcta en la red (tareas de 2 acciones); lectura sin cambios |
| `eprop_sup_random` | e-prop con error exacto contra la acción correcta en la red (tareas de 2 acciones); lectura sin cambios |

## temporal_interval (temporal)

Mejor política constante: 50.0 %.

| Arquitectura | Eval limpia | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|
| `eprop_sup_symmetric` | 76.0 % ± 19.3 | 149.9 | 12355 | 19.5 | 322 (13/20) | 4264 |
| `eprop_sup_random` | 80.9 % ± 19.4 | 132.5 | 11888 | 22.2 | 359 (15/20) | 4264 |

## temporal_order (temporal)

Mejor política constante: 50.0 %.

| Arquitectura | Eval limpia | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|
| `eprop_sup_symmetric` | 95.7 % ± 5.5 | 102.4 | 7570 | 19.4 | 182 (20/20) | 4264 |
| `eprop_sup_random` | 96.6 % ± 3.1 | 104.1 | 7624 | 19.8 | 193 (20/20) | 4264 |

## xor_and (logic)

Mejor política constante: 75.0 %.

| Arquitectura | Eval limpia | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|
| `eprop_sup_symmetric` | 94.9 % ± 5.6 | 91.3 | 6899 | 24.5 | 122 (20/20) | 4193 |
| `eprop_sup_random` | 88.5 % ± 8.5 | 93.6 | 6964 | 21.7 | 132 (20/20) | 4193 |

## Lectura

- Un intervalo de confianza que cruza 0 significa que con estas semillas no hay diferencia demostrada.
- En las tareas temporales todas las arquitecturas de pulsos reciben el mismo patrón ya formado; el codificador no interviene y la diferencia proviene de la red (retardos) y del decodificador.
- Las observaciones de SkillWorld son binarias: ahí los codificadores binario y de latencia producen el mismo tren de pulsos.
- `no_output_fraction` alto indica decisiones tomadas al azar por falta de pulsos de salida.

Tiempo total: 383.0 s (ver timing.csv).
