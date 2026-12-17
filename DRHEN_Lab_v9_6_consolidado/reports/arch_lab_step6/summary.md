# DRHEN Neural Architecture Lab — resumen

Réplicas: 5 (semillas 1–5). Episodios de entrenamiento: 300 (skill) / 6000 (lógicas y temporales). Evaluación congelada: 100 / 1000 episodios por condición. Ventana de decisión: 40 ticks (skill) / 120 ticks (lógicas y temporales).

Valores: media ± desviación estándar entre semillas. Los pulsos, las operaciones y la latencia se miden en la evaluación limpia, en tiempo simulado. Operaciones = eventos sinápticos (sumas) en los cerebros de pulsos y multiplicaciones-acumulación (MAC) en los controles sin pulsos.

## Arquitecturas

| Nombre | Mecanismos |
|---|---|
| `ann_counts` | Control sin pulsos: LayerNorm-Linear-GELU-Linear (64), lee pulsos por canal; actor-crítico + Adam |
| `ann_raster` | Control sin pulsos: LayerNorm-Linear-GELU-Linear (64), lee pulsos por canal y por tick; actor-crítico + Adam |
| `stab_all` | readout_binned_delays + entropía + tasa de lectura y plasticidad de red decrecientes |
| `eprop_symmetric` | stab_all con la red aprendiendo por e-prop (señal por neurona con los pesos de la lectura) |

## nextchar (language)

Mejor política constante: 21.2 %.

| Arquitectura | Eval limpia | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|
| `ann_counts` | 37.6 % ± 3.3 | 0.0 | 2646 | — | nunca | 2792 |
| `ann_raster` | 34.3 % ± 3.7 | 0.0 | 216486 | — | nunca | 223112 |
| `stab_all` | 27.4 % ± 10.6 | 190.3 | 47643 | 1.8 | nunca | 14066 |
| `eprop_symmetric` | 33.6 % ± 4.3 | 189.5 | 47595 | 1.7 | nunca | 14066 |

## Lectura

- Un intervalo de confianza que cruza 0 significa que con estas semillas no hay diferencia demostrada.
- En las tareas temporales todas las arquitecturas de pulsos reciben el mismo patrón ya formado; el codificador no interviene y la diferencia proviene de la red (retardos) y del decodificador.
- Las observaciones de SkillWorld son binarias: ahí los codificadores binario y de latencia producen el mismo tren de pulsos.
- `no_output_fraction` alto indica decisiones tomadas al azar por falta de pulsos de salida.

Tiempo total: 363.2 s (ver timing.csv).
