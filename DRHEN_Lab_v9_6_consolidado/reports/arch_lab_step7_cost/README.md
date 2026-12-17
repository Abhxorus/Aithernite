# Paso 7: frente costo-precisión en la misma CPU

Generado por `drhen_cost_bench` (un hilo, sin otra carga; entrena 1 500 episodios y evalúa 500 decisiones
congeladas por punto; 5 semillas; media ± desviación entre semillas). Datos crudos: `cost_frontier.csv`.

* **Operaciones por decisión**: eventos sinápticos (SNN, incluye las sumas de la lectura dispersa) o
  multiplicaciones-acumulación (controles). Un evento es una suma; una multiplicación-acumulación es
  más cara, así que no son unidades equivalentes: se muestran juntas, no se suman.
* **µs por decisión**: tiempo medido de `act()` en esta CPU. Los controles se midieron tal como están
  implementados (con asignaciones de memoria) y también con un producto matriz-vector ajustado
  ("ajustado"), que es una cota inferior razonable de un MLP denso.
* SNN "denso" = simulación original; "eventos" = `FrozenEventNet` sobre el mismo cerebro (mismas
  decisiones, ver `la_inferencia_por_eventos_da_las_mismas_decisiones_que_la_simulacion_densa`).
* `ann_times` solo ve el instante del primer pulso de cada canal: resuelve temporal_order pero no
  temporal_interval (49.8–50.8 %), porque el intervalo se mide entre pulsos del mismo canal.

| Tarea | Punto | Acierto | Operaciones por decisión | µs por decisión (CPU) | µs ajustado (solo controles) |
|---|---|---|---|---|---|
| xor_and | ann_counts_h8 | 100.0 ± 0.1 % | 70 | 3.6 | 0.023 |
| xor_and | ann_times_h8 | 100.0 ± 0.1 % | 124 | 3.5 | 0.032 |
| xor_and | ann_raster_h8 | 98.8 ± 1.6 % | 6550 | 8.5 | 3.111 |
| xor_and | stab_all_h60 (eventos) | 94.7 ± 4.6 % | 2572 | 87.7 |  |
| xor_and | stab_all_h120 (eventos) | 97.2 ± 5.0 % | 5967 | 160.0 |  |
| xor_and | stab_all_h120 (denso) | 97.2 ± 5.0 % | 7112 | 851.9 |  |
| xor_and | floor_h120 (eventos) | 91.2 ± 5.4 % | 5770 | 157.7 |  |
| temporal_interval | ann_raster_h4 | 91.5 ± 7.8 % | 4848 | 6.2 | 2.692 |
| temporal_interval | ann_raster_h8 | 100.0 ± 0.0 % | 8728 | 8.0 | 4.378 |
| temporal_interval | ann_counts_h8 | 49.8 ± 1.7 % | 88 | 1.4 | 0.027 |
| temporal_interval | stab_all_h60 (eventos) | 90.5 ± 2.9 % | 5342 | 116.2 |  |
| temporal_interval | stab_all_h120 (eventos) | 83.2 ± 19.1 % | 12248 | 285.5 |  |
| temporal_interval | stab_all_h120 (denso) | 83.2 ± 19.1 % | 13247 | 990.4 |  |
| temporal_order | ann_times_h4 | 100.0 ± 0.0 % | 88 | 1.1 | 0.026 |
| temporal_order | ann_raster_h4 | 95.8 ± 6.1 % | 4848 | 4.8 | 2.157 |
| temporal_order | ann_raster_h8 | 100.0 ± 0.0 % | 8728 | 7.0 | 4.112 |
| temporal_order | stab_all_h60 (eventos) | 88.9 ± 14.1 % | 2626 | 65.9 |  |
| temporal_order | stab_all_h120 (eventos) | 96.4 ± 4.5 % | 6482 | 130.5 |  |
| temporal_order | stab_all_h120 (denso) | 96.5 ± 4.2 % | 7632 | 853.0 |  |

## Lectura

1. **El motor por eventos acelera a la SNN entre 4.4 y 7.3 veces** (por no integrar las neuronas sin
   corriente y por hacer la lectura dispersa) con las mismas decisiones; es la mejora real que se
   puede obtener de saltarse el trabajo en una CPU.
2. **Aun así, el control más pequeño que iguala o supera la precisión es mucho más barato.**
   xor_and: 70 multiplicaciones-acumulación y 3.6 µs (0.02 µs ajustado) con 100 %, frente a
   2 572–5 967 eventos y 88–160 µs de la SNN con 95–97 %: unas 35–85 veces más operaciones y 25–45
   veces más tiempo (más de 1 000 veces frente al control ajustado).
3. **Las tareas temporales son el único caso donde las operaciones de la SNN son comparables.**
   temporal_interval: la SNN reducida llega a 90.5 % con 5 342 eventos; el control raster pequeño
   a 91.5 % con 4 848 multiplicaciones-acumulación y a 100 % con 8 728. Aquí una suma por evento
   podría compensar el costo de energía en hardware dedicado, pero en esta CPU la SNN tarda 116 µs
   frente a 6 µs (2.7 µs ajustado). La SNN completa (h120) empeora y tiene mucha variación.
4. **Un control con características de tiempo tampoco es trivial:** `ann_times` resuelve
   temporal_order con 88 operaciones (100 % con 4 neuronas ocultas, pero inestable con 8: 89.5 ± 23 %)
   y falla temporal_interval.
5. **Límites de esta medición:** tareas diminutas; el control "raster" expande el tiempo a 960
   entradas, lo que penaliza sus operaciones por elección de codificación; la SNN usa 120 ticks por
   decisión; no se midió energía real ni hardware neuromórfico.
