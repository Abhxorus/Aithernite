# DRHEN Neural Architecture Lab — resumen

Réplicas: 20 (semillas 1–20). Episodios de entrenamiento: 300 (skill) / 1500 (lógicas y temporales). Evaluación congelada: 100 / 200 episodios por condición. Ventana de decisión: 40 ticks (skill) / 120 ticks (lógicas y temporales).

Valores: media ± desviación estándar entre semillas. Los pulsos, las operaciones y la latencia se miden en la evaluación limpia, en tiempo simulado. Operaciones = eventos sinápticos (sumas) en los cerebros de pulsos y multiplicaciones-acumulación (MAC) en los controles sin pulsos.

## Arquitecturas

| Nombre | Mecanismos |
|---|---|
| `eprop_symmetric` | stab_all con la red aprendiendo por e-prop (señal por neurona con los pesos de la lectura) |
| `eprop_random` | stab_all con la red aprendiendo por e-prop (retroalimentación aleatoria fija) |

## temporal_interval (temporal)

Mejor política constante: 50.0 %.

| Arquitectura | Eval limpia | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|
| `eprop_symmetric` | 79.1 % ± 18.3 | 128.9 | 11780 | 21.9 | 334 (15/20) | 4264 |
| `eprop_random` | 81.4 % ± 17.7 | 131.1 | 11847 | 23.3 | 415 (14/20) | 4264 |

## temporal_order (temporal)

Mejor política constante: 50.0 %.

| Arquitectura | Eval limpia | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|
| `eprop_symmetric` | 96.2 % ± 3.8 | 101.7 | 7549 | 19.8 | 175 (20/20) | 4264 |
| `eprop_random` | 95.0 % ± 5.4 | 103.2 | 7600 | 20.4 | 183 (20/20) | 4264 |

## xor_and (logic)

Mejor política constante: 75.0 %.

| Arquitectura | Eval limpia | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|
| `eprop_symmetric` | 91.5 % ± 7.9 | 92.8 | 6943 | 22.5 | 128 (20/20) | 4193 |
| `eprop_random` | 86.8 % ± 8.1 | 93.5 | 6964 | 21.5 | 129 (20/20) | 4193 |

## Lectura

- Un intervalo de confianza que cruza 0 significa que con estas semillas no hay diferencia demostrada.
- En las tareas temporales todas las arquitecturas de pulsos reciben el mismo patrón ya formado; el codificador no interviene y la diferencia proviene de la red (retardos) y del decodificador.
- Las observaciones de SkillWorld son binarias: ahí los codificadores binario y de latencia producen el mismo tren de pulsos.
- `no_output_fraction` alto indica decisiones tomadas al azar por falta de pulsos de salida.

Tiempo total: 388.9 s (ver timing.csv).
