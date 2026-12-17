# DRHEN Neural Architecture Lab — resumen

Réplicas: 5 (semillas 1–5). Episodios de entrenamiento: 300 (skill) / 1500 (lógicas y temporales). Evaluación congelada: 60 / 200 episodios por condición. Ventana de decisión: 40 ticks (skill) / 120 ticks (lógicas y temporales).

Valores: media ± desviación estándar entre semillas. Los pulsos, las operaciones y la latencia se miden en la evaluación limpia, en tiempo simulado. Operaciones = eventos sinápticos (sumas) en los cerebros de pulsos y multiplicaciones-acumulación (MAC) en los controles sin pulsos.

## Arquitecturas

| Nombre | Mecanismos |
|---|---|
| `baseline` | Frecuencia (Bernoulli) + conteo de spikes, retardo 1: cerebro DRHEN actual |
| `readout_binned_delays` | Red de pulsos que aprende + capa de lectura entrenada por tramos de la ventana + retardos 1-4 / 1-8 / 1-4 |
| `stab_entropy` | readout_binned_delays + regularización de entropía en la lectura |
| `stab_lrdecay` | readout_binned_delays + tasa de lectura decreciente |
| `stab_netanneal` | readout_binned_delays + plasticidad de la red decreciente |
| `stab_all` | readout_binned_delays + entropía + tasa de lectura y plasticidad de red decrecientes |
| `ann_raster` | Control sin pulsos: LayerNorm-Linear-GELU-Linear (64), lee pulsos por canal y por tick; actor-crítico + Adam |
| `random_policy` | Acción uniforme al azar (referencia) |

## navigate (skill)

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 56.5 | 1975 | 7.8 | 50 (5/5) | 4651 |
| `readout_binned_delays` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 32.8 | 4290 | 10.1 | 73 (5/5) | 4651 |
| `stab_entropy` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 33.4 | 4300 | 10.0 | 83 (5/5) | 4651 |
| `stab_lrdecay` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 37.9 | 4435 | 9.5 | 104 (5/5) | 4651 |
| `stab_netanneal` | 100.0 % ± 0.0 | 98.0 % ± 4.5 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 29.0 | 4174 | 9.9 | 88 (5/5) | 4651 |
| `stab_all` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 33.8 | 4304 | 8.8 | 226 (5/5) | 4651 |
| `ann_raster` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 0.0 | 21576 | — | 72 (5/5) | 22037 |
| `random_policy` | 35.7 % ± 4.0 | 35.7 % ± 4.0 | 35.7 % ± 4.0 | 35.7 % ± 4.0 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `readout_binned_delays`: +0.0 pp [0.0, 0.0], 0/0/5
- `stab_entropy`: +0.0 pp [0.0, 0.0], 0/0/5
- `stab_lrdecay`: +0.0 pp [0.0, 0.0], 0/0/5
- `stab_netanneal`: +0.0 pp [0.0, 0.0], 0/0/5
- `stab_all`: +0.0 pp [0.0, 0.0], 0/0/5
- `ann_raster`: +0.0 pp [0.0, 0.0], 0/0/5

## avoid (skill)

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 90.3 % ± 2.2 | 90.0 % ± 4.2 | 89.3 % ± 3.8 | 90.3 % ± 1.8 | 67.1 | 2996 | 6.8 | 86 (5/5) | 4651 |
| `readout_binned_delays` | 93.0 % ± 2.7 | 91.7 % ± 3.1 | 90.7 % ± 2.8 | 93.0 % ± 4.6 | 36.1 | 5061 | 9.5 | 148 (5/5) | 4651 |
| `stab_entropy` | 90.7 % ± 2.5 | 89.0 % ± 2.8 | 90.7 % ± 1.5 | 91.3 % ± 1.4 | 37.2 | 5088 | 9.4 | 151 (5/5) | 4651 |
| `stab_lrdecay` | 92.7 % ± 4.5 | 93.0 % ± 4.1 | 94.0 % ± 2.5 | 92.7 % ± 3.5 | 40.9 | 5178 | 9.1 | 206 (5/5) | 4651 |
| `stab_netanneal` | 92.0 % ± 2.2 | 90.3 % ± 3.6 | 91.7 % ± 2.0 | 92.3 % ± 2.5 | 37.8 | 5097 | 9.5 | 185 (5/5) | 4651 |
| `stab_all` | 81.7 % ± 15.3 | 70.0 % ± 23.3 | 77.0 % ± 22.3 | 79.0 % ± 20.0 | 34.8 | 4960 | 9.6 | nunca | 4651 |
| `ann_raster` | 92.7 % ± 1.9 | 92.7 % ± 3.5 | 93.3 % ± 4.7 | 92.7 % ± 3.5 | 0.0 | 21576 | — | 134 (5/5) | 22037 |
| `random_policy` | 28.3 % ± 7.8 | 28.3 % ± 7.8 | 28.3 % ± 7.8 | 28.3 % ± 7.8 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `readout_binned_delays`: +2.7 pp [-1.6, 7.0], 3/1/1
- `stab_entropy`: +0.3 pp [-2.4, 3.0], 3/1/1
- `stab_lrdecay`: +2.3 pp [-4.1, 8.8], 2/1/2
- `stab_netanneal`: +1.7 pp [-0.9, 4.2], 4/1/0
- `stab_all`: -8.7 pp [-26.0, 8.7], 1/4/0
- `ann_raster`: +2.3 pp [-2.0, 6.6], 4/1/0

## collect_return (skill)

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 86.7 % ± 2.4 | 78.0 % ± 8.3 | 85.0 % ± 2.4 | 85.3 % ± 1.8 | 65.1 | 2949 | 6.9 | 80 (5/5) | 4651 |
| `readout_binned_delays` | 87.3 % ± 1.5 | 85.7 % ± 4.2 | 88.3 % ± 3.5 | 87.0 % ± 4.1 | 38.8 | 5159 | 10.0 | 181 (5/5) | 4651 |
| `stab_entropy` | 87.7 % ± 3.7 | 85.7 % ± 1.9 | 88.3 % ± 1.2 | 89.0 % ± 5.6 | 38.2 | 5135 | 9.9 | 175 (5/5) | 4651 |
| `stab_lrdecay` | 91.0 % ± 4.2 | 87.7 % ± 4.0 | 89.7 % ± 2.7 | 90.0 % ± 3.5 | 43.8 | 5309 | 10.2 | 249 (3/5) | 4651 |
| `stab_netanneal` | 87.0 % ± 4.0 | 85.7 % ± 3.0 | 87.0 % ± 2.7 | 87.7 % ± 4.3 | 37.0 | 5099 | 10.1 | 206 (5/5) | 4651 |
| `stab_all` | 89.3 % ± 2.8 | 85.3 % ± 2.7 | 86.3 % ± 2.7 | 88.3 % ± 4.7 | 37.6 | 5104 | 9.3 | nunca | 4651 |
| `ann_raster` | 91.3 % ± 3.6 | 89.7 % ± 1.8 | 90.0 % ± 2.4 | 91.0 % ± 4.3 | 0.0 | 21576 | — | 174 (5/5) | 22037 |
| `random_policy` | 10.3 % ± 3.4 | 10.3 % ± 3.4 | 10.3 % ± 3.4 | 10.3 % ± 3.4 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `readout_binned_delays`: +0.7 pp [-3.6, 5.0], 2/2/1
- `stab_entropy`: +1.0 pp [-3.0, 5.0], 2/1/2
- `stab_lrdecay`: +4.3 pp [-2.0, 10.6], 4/1/0
- `stab_netanneal`: +0.3 pp [-5.8, 6.4], 2/3/0
- `stab_all`: +2.7 pp [-2.5, 7.9], 4/1/0
- `ann_raster`: +4.7 pp [-0.3, 9.6], 4/0/1

## moving_hazard (skill)

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 85.7 % ± 20.0 | 80.0 % ± 20.8 | 79.3 % ± 22.3 | 82.7 % ± 23.9 | 74.6 | 3235 | 6.3 | 84 (5/5) | 4651 |
| `readout_binned_delays` | 91.7 % ± 2.6 | 94.0 % ± 4.0 | 94.7 % ± 2.7 | 94.7 % ± 3.2 | 37.7 | 5091 | 9.0 | 165 (5/5) | 4651 |
| `stab_entropy` | 92.7 % ± 0.9 | 89.7 % ± 1.8 | 92.0 % ± 4.8 | 91.3 % ± 4.3 | 41.0 | 5197 | 9.0 | 148 (5/5) | 4651 |
| `stab_lrdecay` | 91.3 % ± 1.4 | 90.3 % ± 3.6 | 91.7 % ± 3.5 | 86.0 % ± 12.4 | 43.0 | 5221 | 9.0 | 210 (4/5) | 4651 |
| `stab_netanneal` | 93.7 % ± 2.7 | 92.7 % ± 3.8 | 93.0 % ± 3.2 | 91.3 % ± 1.4 | 37.1 | 5066 | 9.0 | 156 (5/5) | 4651 |
| `stab_all` | 86.7 % ± 6.2 | 77.7 % ± 15.9 | 81.7 % ± 9.9 | 92.0 % ± 5.6 | 35.3 | 5013 | 9.4 | nunca | 4651 |
| `ann_raster` | 93.7 % ± 2.7 | 93.3 % ± 3.9 | 93.3 % ± 3.9 | 94.7 % ± 2.5 | 0.0 | 21576 | — | 143 (5/5) | 22037 |
| `random_policy` | 32.7 % ± 5.1 | 32.7 % ± 5.1 | 32.7 % ± 5.1 | 32.7 % ± 5.1 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `readout_binned_delays`: +6.0 pp [-18.9, 30.9], 1/3/1
- `stab_entropy`: +7.0 pp [-18.3, 32.3], 1/3/1
- `stab_lrdecay`: +5.7 pp [-20.5, 31.9], 1/4/0
- `stab_netanneal`: +8.0 pp [-20.0, 36.0], 1/3/1
- `stab_all`: +1.0 pp [-30.8, 32.8], 1/4/0
- `ann_raster`: +8.0 pp [-19.0, 35.0], 2/2/1

## and (logic)

Mejor política constante: 75.0 %.

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 73.7 % ± 16.3 | 66.5 % ± 13.4 | 70.6 % ± 16.3 | 74.6 % ± 18.0 | 172.6 | 6689 | 14.1 | 288 (5/5) | 4105 |
| `readout_binned_delays` | 99.6 % ± 0.7 | 97.5 % ± 1.7 | 99.3 % ± 0.7 | 99.8 % ± 0.4 | 88.1 | 5722 | 19.4 | 62 (5/5) | 4105 |
| `stab_entropy` | 99.7 % ± 0.7 | 97.6 % ± 2.4 | 99.8 % ± 0.3 | 99.7 % ± 0.4 | 85.0 | 5631 | 20.1 | 62 (5/5) | 4105 |
| `stab_lrdecay` | 100.0 % ± 0.0 | 97.6 % ± 2.2 | 99.6 % ± 0.4 | 99.9 % ± 0.2 | 87.8 | 5724 | 20.1 | 62 (5/5) | 4105 |
| `stab_netanneal` | 99.7 % ± 0.3 | 97.8 % ± 1.1 | 99.6 % ± 0.7 | 99.7 % ± 0.4 | 85.6 | 5649 | 20.3 | 83 (5/5) | 4105 |
| `stab_all` | 99.3 % ± 1.0 | 97.4 % ± 2.6 | 99.0 % ± 1.2 | 99.3 % ± 0.8 | 85.5 | 5648 | 19.1 | 82 (5/5) | 4105 |
| `ann_raster` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 0.0 | 31588 | — | 87 (5/5) | 32203 |
| `random_policy` | 51.9 % ± 2.3 | 51.9 % ± 2.3 | 51.9 % ± 2.3 | 51.9 % ± 2.3 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `readout_binned_delays`: +25.9 pp [6.0, 45.8], 5/0/0
- `stab_entropy`: +26.0 pp [5.9, 46.1], 5/0/0
- `stab_lrdecay`: +26.3 pp [6.1, 46.5], 5/0/0
- `stab_netanneal`: +26.0 pp [6.1, 45.9], 5/0/0
- `stab_all`: +25.6 pp [6.2, 45.0], 5/0/0
- `ann_raster`: +26.3 pp [6.1, 46.5], 5/0/0

## or (logic)

Mejor política constante: 75.0 %.

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 76.4 % ± 16.0 | 73.2 % ± 13.5 | 74.7 % ± 12.9 | 76.8 % ± 14.7 | 194.9 | 7341 | 19.1 | 165 (5/5) | 4105 |
| `readout_binned_delays` | 99.9 % ± 0.2 | 98.2 % ± 1.0 | 99.6 % ± 0.7 | 99.4 % ± 1.3 | 96.3 | 5957 | 19.3 | 53 (5/5) | 4105 |
| `stab_entropy` | 100.0 % ± 0.0 | 98.5 % ± 1.3 | 99.6 % ± 0.7 | 99.9 % ± 0.2 | 96.6 | 5974 | 20.1 | 53 (5/5) | 4105 |
| `stab_lrdecay` | 99.9 % ± 0.2 | 98.1 % ± 2.0 | 99.7 % ± 0.7 | 99.9 % ± 0.2 | 95.4 | 5927 | 19.9 | 53 (5/5) | 4105 |
| `stab_netanneal` | 99.8 % ± 0.3 | 98.4 % ± 1.9 | 99.5 % ± 0.6 | 99.8 % ± 0.3 | 89.1 | 5758 | 20.5 | 52 (5/5) | 4105 |
| `stab_all` | 99.9 % ± 0.2 | 97.8 % ± 1.2 | 99.4 % ± 0.8 | 99.8 % ± 0.4 | 85.4 | 5663 | 20.3 | 53 (5/5) | 4105 |
| `ann_raster` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 0.0 | 31588 | — | 81 (5/5) | 32203 |
| `random_policy` | 47.7 % ± 4.1 | 47.7 % ± 4.1 | 47.7 % ± 4.1 | 47.7 % ± 4.1 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `readout_binned_delays`: +23.5 pp [3.8, 43.2], 5/0/0
- `stab_entropy`: +23.6 pp [3.8, 43.4], 5/0/0
- `stab_lrdecay`: +23.5 pp [3.8, 43.2], 5/0/0
- `stab_netanneal`: +23.4 pp [3.5, 43.3], 5/0/0
- `stab_all`: +23.5 pp [3.8, 43.2], 5/0/0
- `ann_raster`: +23.6 pp [3.8, 43.4], 5/0/0

## nand (logic)

Mejor política constante: 75.0 %.

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 73.1 % ± 12.3 | 68.7 % ± 16.6 | 71.8 % ± 14.1 | 73.4 % ± 11.9 | 177.7 | 6846 | 17.4 | 152 (5/5) | 4105 |
| `readout_binned_delays` | 99.9 % ± 0.2 | 98.5 % ± 0.6 | 99.9 % ± 0.2 | 100.0 % ± 0.0 | 86.8 | 5687 | 20.5 | 62 (5/5) | 4105 |
| `stab_entropy` | 99.8 % ± 0.3 | 98.1 % ± 1.6 | 99.3 % ± 0.8 | 99.8 % ± 0.4 | 85.7 | 5646 | 20.4 | 64 (5/5) | 4105 |
| `stab_lrdecay` | 99.9 % ± 0.2 | 97.8 % ± 1.9 | 99.4 % ± 0.8 | 100.0 % ± 0.0 | 84.8 | 5616 | 19.6 | 62 (5/5) | 4105 |
| `stab_netanneal` | 99.8 % ± 0.3 | 97.5 % ± 1.5 | 99.3 % ± 0.6 | 100.0 % ± 0.0 | 84.5 | 5621 | 19.5 | 65 (5/5) | 4105 |
| `stab_all` | 100.0 % ± 0.0 | 97.6 % ± 1.3 | 99.1 % ± 1.0 | 100.0 % ± 0.0 | 84.2 | 5593 | 19.1 | 64 (5/5) | 4105 |
| `ann_raster` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 0.0 | 31588 | — | 102 (5/5) | 32203 |
| `random_policy` | 48.9 % ± 3.7 | 48.9 % ± 3.7 | 48.9 % ± 3.7 | 48.9 % ± 3.7 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `readout_binned_delays`: +26.8 pp [11.6, 42.0], 5/0/0
- `stab_entropy`: +26.7 pp [11.4, 42.0], 5/0/0
- `stab_lrdecay`: +26.8 pp [11.5, 42.1], 5/0/0
- `stab_netanneal`: +26.7 pp [11.6, 41.8], 5/0/0
- `stab_all`: +26.9 pp [11.6, 42.2], 5/0/0
- `ann_raster`: +26.9 pp [11.6, 42.2], 5/0/0

## not (logic)

Mejor política constante: 50.0 %.

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 98.6 % ± 1.2 | 94.9 % ± 1.7 | 97.5 % ± 2.3 | 99.2 % ± 0.9 | 144.3 | 4820 | 22.4 | 56 (5/5) | 4039 |
| `readout_binned_delays` | 100.0 % ± 0.0 | 99.2 % ± 0.6 | 99.8 % ± 0.3 | 100.0 % ± 0.0 | 69.0 | 4084 | 24.1 | 60 (5/5) | 4039 |
| `stab_entropy` | 100.0 % ± 0.0 | 99.4 % ± 0.4 | 99.9 % ± 0.2 | 100.0 % ± 0.0 | 68.4 | 4081 | 25.9 | 60 (5/5) | 4039 |
| `stab_lrdecay` | 100.0 % ± 0.0 | 99.5 % ± 0.4 | 99.9 % ± 0.2 | 100.0 % ± 0.0 | 69.0 | 4084 | 23.7 | 60 (5/5) | 4039 |
| `stab_netanneal` | 99.9 % ± 0.2 | 98.9 % ± 0.5 | 99.8 % ± 0.3 | 100.0 % ± 0.0 | 65.0 | 3985 | 25.1 | 60 (5/5) | 4039 |
| `stab_all` | 99.7 % ± 0.4 | 97.8 % ± 0.6 | 99.1 % ± 0.4 | 100.0 % ± 0.0 | 61.6 | 3898 | 24.6 | 63 (5/5) | 4039 |
| `ann_raster` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 0.0 | 15858 | — | 73 (5/5) | 16231 |
| `random_policy` | 48.5 % ± 4.8 | 48.5 % ± 4.8 | 48.5 % ± 4.8 | 48.5 % ± 4.8 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `readout_binned_delays`: +1.4 pp [-0.1, 2.9], 5/0/0
- `stab_entropy`: +1.4 pp [-0.1, 2.9], 5/0/0
- `stab_lrdecay`: +1.4 pp [-0.1, 2.9], 5/0/0
- `stab_netanneal`: +1.3 pp [-0.3, 2.9], 4/0/1
- `stab_all`: +1.1 pp [-0.7, 2.9], 4/1/0
- `ann_raster`: +1.4 pp [-0.1, 2.9], 5/0/0

## xor (logic)

Mejor política constante: 50.0 %.

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 82.9 % ± 10.4 | 80.9 % ± 8.5 | 84.5 % ± 7.6 | 79.5 % ± 11.7 | 148.1 | 6001 | 16.0 | 452 (5/5) | 4105 |
| `readout_binned_delays` | 99.7 % ± 0.4 | 98.4 % ± 1.7 | 99.6 % ± 0.4 | 99.9 % ± 0.2 | 81.6 | 5557 | 20.1 | 136 (5/5) | 4105 |
| `stab_entropy` | 99.6 % ± 0.5 | 97.9 % ± 1.9 | 99.8 % ± 0.3 | 99.5 % ± 0.5 | 84.9 | 5669 | 20.2 | 136 (5/5) | 4105 |
| `stab_lrdecay` | 99.9 % ± 0.2 | 98.4 % ± 1.0 | 99.9 % ± 0.2 | 99.9 % ± 0.2 | 82.2 | 5583 | 20.7 | 137 (5/5) | 4105 |
| `stab_netanneal` | 99.5 % ± 0.5 | 96.3 % ± 3.1 | 98.7 % ± 1.4 | 99.2 % ± 0.8 | 81.3 | 5558 | 19.7 | 149 (5/5) | 4105 |
| `stab_all` | 99.8 % ± 0.3 | 97.2 % ± 1.8 | 99.1 % ± 0.9 | 99.8 % ± 0.3 | 81.1 | 5552 | 19.9 | 149 (5/5) | 4105 |
| `ann_raster` | 99.6 % ± 0.9 | 98.8 % ± 2.7 | 98.7 % ± 2.9 | 99.5 % ± 1.1 | 0.0 | 31588 | — | 181 (5/5) | 32203 |
| `random_policy` | 47.8 % ± 4.2 | 47.8 % ± 4.2 | 47.8 % ± 4.2 | 47.8 % ± 4.2 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `readout_binned_delays`: +16.8 pp [3.6, 30.0], 5/0/0
- `stab_entropy`: +16.7 pp [3.8, 29.6], 5/0/0
- `stab_lrdecay`: +17.0 pp [4.3, 29.7], 5/0/0
- `stab_netanneal`: +16.6 pp [3.5, 29.7], 5/0/0
- `stab_all`: +16.9 pp [3.9, 29.9], 5/0/0
- `ann_raster`: +16.7 pp [3.9, 29.5], 5/0/0

## xor_and (logic)

Mejor política constante: 75.0 %.

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 62.2 % ± 10.2 | 51.5 % ± 8.0 | 56.9 % ± 8.8 | 66.5 % ± 6.7 | 169.9 | 7652 | 12.7 | 674 (5/5) | 4163 |
| `readout_binned_delays` | 96.9 % ± 3.9 | 95.9 % ± 2.4 | 97.9 % ± 1.9 | 93.7 % ± 7.2 | 108.3 | 7362 | 23.5 | 80 (5/5) | 4163 |
| `stab_entropy` | 96.0 % ± 7.3 | 96.4 % ± 4.7 | 96.7 % ± 5.8 | 93.3 % ± 8.7 | 108.5 | 7368 | 22.7 | 80 (5/5) | 4163 |
| `stab_lrdecay` | 96.6 % ± 4.5 | 97.3 % ± 2.5 | 97.4 % ± 3.0 | 94.4 % ± 6.3 | 107.3 | 7322 | 22.8 | 80 (5/5) | 4163 |
| `stab_netanneal` | 97.7 % ± 3.5 | 96.7 % ± 1.8 | 98.3 % ± 1.4 | 95.3 % ± 5.6 | 101.5 | 7165 | 23.1 | 100 (5/5) | 4163 |
| `stab_all` | 96.2 % ± 4.6 | 95.1 % ± 4.8 | 96.3 % ± 4.9 | 95.0 % ± 5.1 | 100.5 | 7140 | 22.0 | 79 (5/5) | 4163 |
| `ann_raster` | 98.7 % ± 2.2 | 98.5 % ± 1.8 | 99.0 % ± 2.0 | 98.4 % ± 2.3 | 0.0 | 47318 | — | 129 (5/5) | 48175 |
| `random_policy` | 48.7 % ± 3.1 | 48.7 % ± 3.1 | 48.7 % ± 3.1 | 48.7 % ± 3.1 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `readout_binned_delays`: +34.7 pp [25.1, 44.3], 5/0/0
- `stab_entropy`: +33.8 pp [29.2, 38.4], 5/0/0
- `stab_lrdecay`: +34.4 pp [22.9, 45.9], 5/0/0
- `stab_netanneal`: +35.5 pp [26.9, 44.1], 5/0/0
- `stab_all`: +34.0 pp [26.5, 41.5], 5/0/0
- `ann_raster`: +36.5 pp [26.2, 46.8], 5/0/0

## temporal_order (temporal)

Mejor política constante: 50.0 %.

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 81.1 % ± 6.4 | 68.0 % ± 2.4 | 52.6 % ± 2.3 | 54.4 % ± 3.3 | 207.8 | 9023 | 19.0 | 392 (5/5) | 4240 |
| `readout_binned_delays` | 97.9 % ± 3.6 | 86.4 % ± 6.1 | 80.6 % ± 10.3 | 80.1 % ± 7.1 | 102.4 | 7563 | 17.9 | 218 (5/5) | 4240 |
| `stab_entropy` | 98.2 % ± 3.5 | 85.4 % ± 8.0 | 83.8 % ± 11.9 | 80.6 % ± 13.3 | 103.2 | 7575 | 17.4 | 214 (5/5) | 4240 |
| `stab_lrdecay` | 98.8 % ± 2.1 | 85.5 % ± 6.2 | 79.2 % ± 10.8 | 78.1 % ± 13.2 | 104.6 | 7632 | 18.7 | 231 (5/5) | 4240 |
| `stab_netanneal` | 99.0 % ± 1.7 | 87.5 % ± 6.1 | 81.6 % ± 14.4 | 80.6 % ± 10.7 | 102.3 | 7563 | 18.4 | 165 (5/5) | 4240 |
| `stab_all` | 97.5 % ± 2.6 | 88.3 % ± 2.3 | 80.5 % ± 11.9 | 78.9 % ± 13.0 | 103.5 | 7609 | 17.3 | 202 (5/5) | 4240 |
| `ann_raster` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 80.3 % ± 5.2 | 100.0 % ± 0.0 | 0.0 | 63048 | — | 78 (5/5) | 64147 |
| `random_policy` | 49.1 % ± 3.0 | 49.1 % ± 3.0 | 49.1 % ± 3.0 | 49.1 % ± 3.0 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `readout_binned_delays`: +16.8 pp [5.4, 28.2], 5/0/0
- `stab_entropy`: +17.1 pp [9.2, 25.0], 5/0/0
- `stab_lrdecay`: +17.7 pp [10.3, 25.1], 5/0/0
- `stab_netanneal`: +17.9 pp [10.6, 25.2], 5/0/0
- `stab_all`: +16.4 pp [6.3, 26.5], 5/0/0
- `ann_raster`: +18.9 pp [11.0, 26.8], 5/0/0

## temporal_interval (temporal)

Mejor política constante: 50.0 %.

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 65.8 % ± 6.1 | 54.4 % ± 1.2 | 55.7 % ± 2.2 | 69.2 % ± 7.9 | 312.1 | 15522 | 11.1 | 444 (5/5) | 4240 |
| `readout_binned_delays` | 72.8 % ± 20.8 | 57.8 % ± 13.2 | 56.6 % ± 9.3 | 64.3 % ± 17.4 | 218.7 | 14372 | 18.2 | 389 (3/5) | 4240 |
| `stab_entropy` | 67.1 % ± 21.1 | 54.9 % ± 4.7 | 59.1 % ± 11.4 | 64.8 % ± 18.2 | 244.3 | 15158 | 19.4 | 393 (3/5) | 4240 |
| `stab_lrdecay` | 76.1 % ± 22.7 | 54.1 % ± 3.0 | 60.4 % ± 9.0 | 74.0 % ± 20.8 | 207.0 | 14039 | 18.4 | 359 (3/5) | 4240 |
| `stab_netanneal` | 74.2 % ± 21.0 | 54.2 % ± 4.4 | 57.6 % ± 7.1 | 74.1 % ± 21.3 | 206.0 | 14005 | 18.3 | 431 (4/5) | 4240 |
| `stab_all` | 85.9 % ± 7.4 | 61.5 % ± 8.1 | 62.8 % ± 7.3 | 76.5 % ± 16.2 | 189.6 | 13498 | 17.0 | 359 (4/5) | 4240 |
| `ann_raster` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 90.8 % ± 4.7 | 100.0 % ± 0.0 | 0.0 | 63048 | — | 59 (5/5) | 64147 |
| `random_policy` | 51.6 % ± 1.4 | 51.6 % ± 1.4 | 51.6 % ± 1.4 | 51.6 % ± 1.4 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `readout_binned_delays`: +7.0 pp [-16.6, 30.6], 3/2/0
- `stab_entropy`: +1.3 pp [-25.0, 27.6], 2/3/0
- `stab_lrdecay`: +10.3 pp [-18.1, 38.7], 3/2/0
- `stab_netanneal`: +8.4 pp [-18.1, 34.9], 3/2/0
- `stab_all`: +20.1 pp [9.0, 31.2], 5/0/0
- `ann_raster`: +34.2 pp [26.6, 41.8], 5/0/0

## Lectura

- Un intervalo de confianza que cruza 0 significa que con estas semillas no hay diferencia demostrada.
- En las tareas temporales todas las arquitecturas de pulsos reciben el mismo patrón ya formado; el codificador no interviene y la diferencia proviene de la red (retardos) y del decodificador.
- Las observaciones de SkillWorld son binarias: ahí los codificadores binario y de latencia producen el mismo tren de pulsos.
- `no_output_fraction` alto indica decisiones tomadas al azar por falta de pulsos de salida.

Tiempo total: 2709.2 s (ver timing.csv).
