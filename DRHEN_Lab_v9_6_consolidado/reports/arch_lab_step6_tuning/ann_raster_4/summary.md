# DRHEN Neural Architecture Lab — resumen

Réplicas: 3 (semillas 101–103). Episodios de entrenamiento: 300 (skill) / 6000 (lógicas y temporales). Evaluación congelada: 40 / 500 episodios por condición. Ventana de decisión: 40 ticks (skill) / 120 ticks (lógicas y temporales).

Valores: media ± desviación estándar entre semillas. Los pulsos, las operaciones y la latencia se miden en la evaluación limpia, en tiempo simulado. Operaciones = eventos sinápticos (sumas) en los cerebros de pulsos y multiplicaciones-acumulación (MAC) en los controles sin pulsos.

## Arquitecturas

| Nombre | Mecanismos |
|---|---|
| `ann_raster` | Control sin pulsos: LayerNorm-Linear-GELU-Linear (64), lee pulsos por canal y por tick; actor-crítico + Adam |

## nextchar (language)

Mejor política constante: 21.2 %.

| Arquitectura | Eval limpia | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|
| `ann_raster` | 18.5 % ± 3.8 | 0.0 | 216486 | — | nunca | 223112 |

## Lectura

- Un intervalo de confianza que cruza 0 significa que con estas semillas no hay diferencia demostrada.
- En las tareas temporales todas las arquitecturas de pulsos reciben el mismo patrón ya formado; el codificador no interviene y la diferencia proviene de la red (retardos) y del decodificador.
- Las observaciones de SkillWorld son binarias: ahí los codificadores binario y de latencia producen el mismo tren de pulsos.
- `no_output_fraction` alto indica decisiones tomadas al azar por falta de pulsos de salida.

Tiempo total: 237.7 s (ver timing.csv).
