# Confirmación del paso 3 (20 semillas)

Tareas: temporal_interval, temporal_order, xor_and. Semillas 1–20, sin ruido, curvas de 10 × 40.
Cada carpeta es una corrida; las semillas de entorno dependen solo de la tarea y la semilla, así
que las comparaciones entre carpetas son pareadas.

| Carpeta | Arquitectura | Ajustes |
|---|---|---|
| full | readout_binned_delays (base) y stab_all | base: readout_lr 0.01, 4 tramos; stab_all: entropía 0.03, decaimiento 1000, recocido 1000 |
| no_entropy | stab_all | entropía 0 |
| no_decay | stab_all | decaimiento de la lectura 0 |
| no_anneal | stab_all | recocido de la red 0 |
| entropy_only | stab_entropy | entropía 0.03 |

temporal_interval (media ± DE, peor semilla, semillas por debajo de 60 %):

| Variante | Éxito | Peor | < 60 % | Frente a la base (pp, IC 95 %, Wilcoxon) |
|---|---|---|---|---|
| Base sin estabilizar | 72.5 ± 20.6 | 45.0 | 8/20 | — |
| stab_all | 87.4 ± 11.2 | 51.0 | 1/20 | +14.8 [5.5, 24.2], p = 0.004 |
| sin entropía | 83.6 ± 15.6 | 48.5 | 3/20 | +11.1 [2.1, 20.0], p = 0.023 |
| sin decaimiento de la lectura | 85.8 ± 13.5 | 48.5 | 2/20 | +13.2 [3.8, 22.7], p = 0.015 |
| sin recocido de la red | 81.2 ± 16.3 | 46.5 | 4/20 | +8.7 [−1.4, 18.8], p = 0.102 |
| solo entropía 0.03 | 79.7 ± 18.3 | 46.5 | 5/20 | +7.2 [−2.0, 16.3], p = 0.103 |

En temporal_order y xor_and ninguna variante difiere de la base en más de 1 pp.
