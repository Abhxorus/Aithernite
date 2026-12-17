# DRHEN Neural Architecture Lab — resumen

Réplicas: 5 (semillas 1–5). Episodios de entrenamiento: 300 (skill) / 1500 (lógicas y temporales). Evaluación congelada: 60 / 200 episodios por condición. Ventana de decisión: 40 ticks (skill) / 120 ticks (lógicas y temporales).

Valores: media ± desviación estándar entre semillas. Los pulsos, las operaciones y la latencia se miden en la evaluación limpia, en tiempo simulado. Operaciones = eventos sinápticos (sumas) en los cerebros de pulsos y multiplicaciones-acumulación (MAC) en los controles sin pulsos.

## Arquitecturas

| Nombre | Mecanismos |
|---|---|
| `baseline` | Frecuencia (Bernoulli) + conteo de spikes, retardo 1: cerebro DRHEN actual |
| `delays_only` | Ablación: baseline con los retardos de temporal_pulse |
| `readout_plastic` | Red de pulsos que sigue aprendiendo (crédito enrutado a la acción leída) + capa de lectura entrenada |
| `readout_binned` | Red de pulsos que aprende + capa de lectura entrenada por tramos de la ventana |
| `readout_binned_delays` | Red de pulsos que aprende + capa de lectura entrenada por tramos de la ventana + retardos 1-4 / 1-8 / 1-4 |
| `ann_counts` | Control sin pulsos: LayerNorm-Linear-GELU-Linear (64), lee pulsos por canal; actor-crítico + Adam |
| `ann_raster` | Control sin pulsos: LayerNorm-Linear-GELU-Linear (64), lee pulsos por canal y por tick; actor-crítico + Adam |
| `random_policy` | Acción uniforme al azar (referencia) |

## navigate (skill)

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 56.5 | 1975 | 7.8 | 50 (5/5) | 4651 |
| `delays_only` | 97.7 % ± 2.2 | 75.7 % ± 21.6 | 87.7 % ± 11.4 | 91.0 % ± 12.7 | 46.3 | 1614 | 6.4 | 51 (5/5) | 4651 |
| `readout_plastic` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 38.3 | 2281 | 11.2 | 75 (5/5) | 4651 |
| `readout_binned` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 40.1 | 4508 | 11.1 | 83 (5/5) | 4651 |
| `readout_binned_delays` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 32.8 | 4290 | 10.1 | 73 (5/5) | 4651 |
| `ann_counts` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 0.0 | 392 | — | 121 (5/5) | 469 |
| `ann_raster` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 0.0 | 21576 | — | 72 (5/5) | 22037 |
| `random_policy` | 35.7 % ± 4.0 | 35.7 % ± 4.0 | 35.7 % ± 4.0 | 35.7 % ± 4.0 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `delays_only`: -2.3 pp [-5.1, 0.4], 0/3/2
- `readout_plastic`: +0.0 pp [0.0, 0.0], 0/0/5
- `readout_binned`: +0.0 pp [0.0, 0.0], 0/0/5
- `readout_binned_delays`: +0.0 pp [0.0, 0.0], 0/0/5
- `ann_counts`: +0.0 pp [0.0, 0.0], 0/0/5
- `ann_raster`: +0.0 pp [0.0, 0.0], 0/0/5

## avoid (skill)

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 90.3 % ± 2.2 | 90.0 % ± 4.2 | 89.3 % ± 3.8 | 90.3 % ± 1.8 | 67.1 | 2996 | 6.8 | 86 (5/5) | 4651 |
| `delays_only` | 87.0 % ± 4.1 | 76.3 % ± 12.8 | 80.3 % ± 9.7 | 80.3 % ± 7.4 | 61.9 | 2817 | 5.5 | 159 (5/5) | 4651 |
| `readout_plastic` | 92.3 % ± 2.5 | 92.7 % ± 2.5 | 92.0 % ± 3.0 | 93.3 % ± 2.0 | 41.1 | 3030 | 10.5 | 124 (5/5) | 4651 |
| `readout_binned` | 92.7 % ± 2.8 | 93.3 % ± 3.5 | 92.7 % ± 3.0 | 93.3 % ± 2.0 | 41.8 | 5229 | 10.0 | 156 (5/5) | 4651 |
| `readout_binned_delays` | 93.0 % ± 2.7 | 91.7 % ± 3.1 | 90.7 % ± 2.8 | 93.0 % ± 4.6 | 36.1 | 5061 | 9.5 | 148 (5/5) | 4651 |
| `ann_counts` | 94.0 % ± 3.5 | 94.0 % ± 2.5 | 93.7 % ± 2.5 | 93.0 % ± 3.8 | 0.0 | 392 | — | 246 (5/5) | 469 |
| `ann_raster` | 92.7 % ± 1.9 | 92.7 % ± 3.5 | 93.3 % ± 4.7 | 92.7 % ± 3.5 | 0.0 | 21576 | — | 134 (5/5) | 22037 |
| `random_policy` | 28.3 % ± 7.8 | 28.3 % ± 7.8 | 28.3 % ± 7.8 | 28.3 % ± 7.8 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `delays_only`: -3.3 pp [-8.2, 1.5], 1/4/0
- `readout_plastic`: +2.0 pp [-2.5, 6.5], 4/1/0
- `readout_binned`: +2.3 pp [-1.1, 5.8], 3/0/2
- `readout_binned_delays`: +2.7 pp [-1.6, 7.0], 3/1/1
- `ann_counts`: +3.7 pp [-2.6, 9.9], 4/1/0
- `ann_raster`: +2.3 pp [-2.0, 6.6], 4/1/0

## collect_return (skill)

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 86.7 % ± 2.4 | 78.0 % ± 8.3 | 85.0 % ± 2.4 | 85.3 % ± 1.8 | 65.1 | 2949 | 6.9 | 80 (5/5) | 4651 |
| `delays_only` | 78.0 % ± 21.4 | 68.7 % ± 28.4 | 71.7 % ± 25.3 | 75.7 % ± 23.4 | 56.2 | 2651 | 5.6 | 125 (5/5) | 4651 |
| `readout_plastic` | 89.7 % ± 2.5 | 86.7 % ± 3.5 | 89.7 % ± 2.5 | 89.0 % ± 0.9 | 46.0 | 3185 | 10.4 | 153 (5/5) | 4651 |
| `readout_binned` | 91.3 % ± 2.7 | 87.3 % ± 2.5 | 88.3 % ± 2.4 | 91.7 % ± 2.6 | 45.2 | 5367 | 10.6 | 159 (5/5) | 4651 |
| `readout_binned_delays` | 87.3 % ± 1.5 | 85.7 % ± 4.2 | 88.3 % ± 3.5 | 87.0 % ± 4.1 | 38.8 | 5159 | 10.0 | 181 (5/5) | 4651 |
| `ann_counts` | 83.0 % ± 19.6 | 81.7 % ± 22.5 | 82.3 % ± 21.0 | 81.0 % ± 22.3 | 0.0 | 392 | — | 297 (1/5) | 469 |
| `ann_raster` | 91.3 % ± 3.6 | 89.7 % ± 1.8 | 90.0 % ± 2.4 | 91.0 % ± 4.3 | 0.0 | 21576 | — | 174 (5/5) | 22037 |
| `random_policy` | 10.3 % ± 3.4 | 10.3 % ± 3.4 | 10.3 % ± 3.4 | 10.3 % ± 3.4 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `delays_only`: -8.7 pp [-34.4, 17.1], 2/3/0
- `readout_plastic`: +3.0 pp [-1.0, 7.0], 4/1/0
- `readout_binned`: +4.7 pp [1.6, 7.7], 5/0/0
- `readout_binned_delays`: +0.7 pp [-3.6, 5.0], 2/2/1
- `ann_counts`: -3.7 pp [-29.2, 21.9], 4/1/0
- `ann_raster`: +4.7 pp [-0.3, 9.6], 4/0/1

## moving_hazard (skill)

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 85.7 % ± 20.0 | 80.0 % ± 20.8 | 79.3 % ± 22.3 | 82.7 % ± 23.9 | 74.6 | 3235 | 6.3 | 84 (5/5) | 4651 |
| `delays_only` | 80.7 % ± 14.5 | 77.7 % ± 19.3 | 80.7 % ± 13.3 | 79.0 % ± 8.9 | 67.8 | 2971 | 5.0 | 187 (5/5) | 4651 |
| `readout_plastic` | 91.3 % ± 2.5 | 92.0 % ± 2.7 | 91.7 % ± 3.3 | 92.7 % ± 4.3 | 44.8 | 3149 | 10.3 | 143 (5/5) | 4651 |
| `readout_binned` | 93.7 % ± 1.8 | 90.7 % ± 3.5 | 88.0 % ± 1.8 | 92.7 % ± 4.9 | 41.5 | 5210 | 10.1 | 164 (5/5) | 4651 |
| `readout_binned_delays` | 91.7 % ± 2.6 | 94.0 % ± 4.0 | 94.7 % ± 2.7 | 94.7 % ± 3.2 | 37.7 | 5091 | 9.0 | 165 (5/5) | 4651 |
| `ann_counts` | 95.7 % ± 1.9 | 95.7 % ± 3.0 | 97.3 % ± 1.5 | 94.7 % ± 3.0 | 0.0 | 392 | — | 250 (5/5) | 469 |
| `ann_raster` | 93.7 % ± 2.7 | 93.3 % ± 3.9 | 93.3 % ± 3.9 | 94.7 % ± 2.5 | 0.0 | 21576 | — | 143 (5/5) | 22037 |
| `random_policy` | 32.7 % ± 5.1 | 32.7 % ± 5.1 | 32.7 % ± 5.1 | 32.7 % ± 5.1 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `delays_only`: -5.0 pp [-27.9, 17.9], 1/4/0
- `readout_plastic`: +5.7 pp [-19.5, 30.8], 1/3/1
- `readout_binned`: +8.0 pp [-17.8, 33.8], 2/2/1
- `readout_binned_delays`: +6.0 pp [-18.9, 30.9], 1/3/1
- `ann_counts`: +10.0 pp [-14.5, 34.5], 3/1/1
- `ann_raster`: +8.0 pp [-19.0, 35.0], 2/2/1

## and (logic)

Mejor política constante: 75.0 %.

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 73.7 % ± 16.3 | 66.5 % ± 13.4 | 70.6 % ± 16.3 | 74.6 % ± 18.0 | 172.6 | 6689 | 14.1 | 288 (5/5) | 4105 |
| `delays_only` | 74.5 % ± 12.6 | 63.0 % ± 19.8 | 69.3 % ± 18.1 | 76.0 % ± 14.9 | 139.7 | 5693 | 11.4 | 365 (5/5) | 4105 |
| `readout_plastic` | 99.8 % ± 0.3 | 98.5 % ± 1.7 | 99.6 % ± 0.4 | 99.8 % ± 0.4 | 98.7 | 5074 | 22.6 | 67 (5/5) | 4105 |
| `readout_binned` | 99.9 % ± 0.2 | 97.9 % ± 1.9 | 100.0 % ± 0.0 | 99.8 % ± 0.4 | 100.0 | 6103 | 22.1 | 67 (5/5) | 4105 |
| `readout_binned_delays` | 99.6 % ± 0.7 | 97.5 % ± 1.7 | 99.3 % ± 0.7 | 99.8 % ± 0.4 | 88.1 | 5722 | 19.4 | 62 (5/5) | 4105 |
| `ann_counts` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 0.0 | 196 | — | 176 (5/5) | 267 |
| `ann_raster` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 0.0 | 31588 | — | 87 (5/5) | 32203 |
| `random_policy` | 51.9 % ± 2.3 | 51.9 % ± 2.3 | 51.9 % ± 2.3 | 51.9 % ± 2.3 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `delays_only`: +0.8 pp [-11.4, 13.0], 2/3/0
- `readout_plastic`: +26.1 pp [5.8, 46.4], 5/0/0
- `readout_binned`: +26.2 pp [6.3, 46.1], 5/0/0
- `readout_binned_delays`: +25.9 pp [6.0, 45.8], 5/0/0
- `ann_counts`: +26.3 pp [6.1, 46.5], 5/0/0
- `ann_raster`: +26.3 pp [6.1, 46.5], 5/0/0

## or (logic)

Mejor política constante: 75.0 %.

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 76.4 % ± 16.0 | 73.2 % ± 13.5 | 74.7 % ± 12.9 | 76.8 % ± 14.7 | 194.9 | 7341 | 19.1 | 165 (5/5) | 4105 |
| `delays_only` | 73.9 % ± 8.5 | 64.7 % ± 8.5 | 69.9 % ± 6.3 | 75.9 % ± 7.7 | 146.3 | 5859 | 13.6 | 416 (5/5) | 4105 |
| `readout_plastic` | 99.9 % ± 0.2 | 98.6 % ± 1.6 | 99.6 % ± 0.5 | 99.5 % ± 0.9 | 106.5 | 5315 | 23.7 | 52 (5/5) | 4105 |
| `readout_binned` | 99.9 % ± 0.2 | 98.5 % ± 1.5 | 99.8 % ± 0.3 | 99.8 % ± 0.3 | 108.7 | 6344 | 23.3 | 54 (5/5) | 4105 |
| `readout_binned_delays` | 99.9 % ± 0.2 | 98.2 % ± 1.0 | 99.6 % ± 0.7 | 99.4 % ± 1.3 | 96.3 | 5957 | 19.3 | 53 (5/5) | 4105 |
| `ann_counts` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 0.0 | 196 | — | 157 (5/5) | 267 |
| `ann_raster` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 0.0 | 31588 | — | 81 (5/5) | 32203 |
| `random_policy` | 47.7 % ± 4.1 | 47.7 % ± 4.1 | 47.7 % ± 4.1 | 47.7 % ± 4.1 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `delays_only`: -2.5 pp [-15.3, 10.3], 3/2/0
- `readout_plastic`: +23.5 pp [3.5, 43.5], 5/0/0
- `readout_binned`: +23.5 pp [3.7, 43.3], 5/0/0
- `readout_binned_delays`: +23.5 pp [3.8, 43.2], 5/0/0
- `ann_counts`: +23.6 pp [3.8, 43.4], 5/0/0
- `ann_raster`: +23.6 pp [3.8, 43.4], 5/0/0

## nand (logic)

Mejor política constante: 75.0 %.

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 73.1 % ± 12.3 | 68.7 % ± 16.6 | 71.8 % ± 14.1 | 73.4 % ± 11.9 | 177.7 | 6846 | 17.4 | 152 (5/5) | 4105 |
| `delays_only` | 71.5 % ± 13.4 | 61.9 % ± 13.1 | 67.2 % ± 13.3 | 73.1 % ± 13.0 | 141.3 | 5720 | 13.1 | 264 (5/5) | 4105 |
| `readout_plastic` | 100.0 % ± 0.0 | 99.4 % ± 0.5 | 99.8 % ± 0.3 | 100.0 % ± 0.0 | 98.3 | 5059 | 22.8 | 96 (5/5) | 4105 |
| `readout_binned` | 99.6 % ± 0.4 | 98.9 % ± 0.9 | 99.4 % ± 0.5 | 99.8 % ± 0.3 | 93.2 | 5892 | 22.4 | 78 (5/5) | 4105 |
| `readout_binned_delays` | 99.9 % ± 0.2 | 98.5 % ± 0.6 | 99.9 % ± 0.2 | 100.0 % ± 0.0 | 86.8 | 5687 | 20.5 | 62 (5/5) | 4105 |
| `ann_counts` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 0.0 | 196 | — | 162 (5/5) | 267 |
| `ann_raster` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 0.0 | 31588 | — | 102 (5/5) | 32203 |
| `random_policy` | 48.9 % ± 3.7 | 48.9 % ± 3.7 | 48.9 % ± 3.7 | 48.9 % ± 3.7 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `delays_only`: -1.6 pp [-9.8, 6.6], 3/2/0
- `readout_plastic`: +26.9 pp [11.6, 42.2], 5/0/0
- `readout_binned`: +26.5 pp [11.4, 41.6], 5/0/0
- `readout_binned_delays`: +26.8 pp [11.6, 42.0], 5/0/0
- `ann_counts`: +26.9 pp [11.6, 42.2], 5/0/0
- `ann_raster`: +26.9 pp [11.6, 42.2], 5/0/0

## not (logic)

Mejor política constante: 50.0 %.

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 98.6 % ± 1.2 | 94.9 % ± 1.7 | 97.5 % ± 2.3 | 99.2 % ± 0.9 | 144.3 | 4820 | 22.4 | 56 (5/5) | 4039 |
| `delays_only` | 98.4 % ± 2.0 | 95.3 % ± 1.8 | 97.3 % ± 1.5 | 99.5 % ± 0.9 | 113.3 | 3860 | 16.7 | 73 (5/5) | 4039 |
| `readout_plastic` | 100.0 % ± 0.0 | 99.2 % ± 0.3 | 99.8 % ± 0.3 | 100.0 % ± 0.0 | 89.8 | 3730 | 32.3 | 58 (5/5) | 4039 |
| `readout_binned` | 100.0 % ± 0.0 | 99.4 % ± 0.2 | 99.9 % ± 0.2 | 100.0 % ± 0.0 | 87.9 | 4666 | 33.4 | 61 (5/5) | 4039 |
| `readout_binned_delays` | 100.0 % ± 0.0 | 99.2 % ± 0.6 | 99.8 % ± 0.3 | 100.0 % ± 0.0 | 69.0 | 4084 | 24.1 | 60 (5/5) | 4039 |
| `ann_counts` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 0.0 | 130 | — | 112 (5/5) | 199 |
| `ann_raster` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 0.0 | 15858 | — | 73 (5/5) | 16231 |
| `random_policy` | 48.5 % ± 4.8 | 48.5 % ± 4.8 | 48.5 % ± 4.8 | 48.5 % ± 4.8 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `delays_only`: -0.2 pp [-1.4, 1.0], 3/2/0
- `readout_plastic`: +1.4 pp [-0.1, 2.9], 5/0/0
- `readout_binned`: +1.4 pp [-0.1, 2.9], 5/0/0
- `readout_binned_delays`: +1.4 pp [-0.1, 2.9], 5/0/0
- `ann_counts`: +1.4 pp [-0.1, 2.9], 5/0/0
- `ann_raster`: +1.4 pp [-0.1, 2.9], 5/0/0

## xor (logic)

Mejor política constante: 50.0 %.

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 82.9 % ± 10.4 | 80.9 % ± 8.5 | 84.5 % ± 7.6 | 79.5 % ± 11.7 | 148.1 | 6001 | 16.0 | 452 (5/5) | 4105 |
| `delays_only` | 72.9 % ± 7.9 | 70.3 % ± 6.7 | 75.6 % ± 4.9 | 68.9 % ± 5.8 | 105.4 | 4720 | 11.6 | 788 (4/5) | 4105 |
| `readout_plastic` | 98.9 % ± 1.5 | 98.0 % ± 1.8 | 99.6 % ± 0.4 | 97.7 % ± 3.9 | 88.6 | 4785 | 22.9 | 136 (5/5) | 4105 |
| `readout_binned` | 99.7 % ± 0.7 | 98.4 % ± 1.4 | 99.8 % ± 0.3 | 99.2 % ± 1.0 | 87.7 | 5752 | 21.5 | 152 (5/5) | 4105 |
| `readout_binned_delays` | 99.7 % ± 0.4 | 98.4 % ± 1.7 | 99.6 % ± 0.4 | 99.9 % ± 0.2 | 81.6 | 5557 | 20.1 | 136 (5/5) | 4105 |
| `ann_counts` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 0.0 | 196 | — | 297 (5/5) | 267 |
| `ann_raster` | 99.6 % ± 0.9 | 98.8 % ± 2.7 | 98.7 % ± 2.9 | 99.5 % ± 1.1 | 0.0 | 31588 | — | 181 (5/5) | 32203 |
| `random_policy` | 47.8 % ± 4.2 | 47.8 % ± 4.2 | 47.8 % ± 4.2 | 47.8 % ± 4.2 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `delays_only`: -10.0 pp [-23.6, 3.6], 1/4/0
- `readout_plastic`: +16.0 pp [3.0, 29.0], 5/0/0
- `readout_binned`: +16.8 pp [3.4, 30.2], 5/0/0
- `readout_binned_delays`: +16.8 pp [3.6, 30.0], 5/0/0
- `ann_counts`: +17.1 pp [4.1, 30.1], 5/0/0
- `ann_raster`: +16.7 pp [3.9, 29.5], 5/0/0

## xor_and (logic)

Mejor política constante: 75.0 %.

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 62.2 % ± 10.2 | 51.5 % ± 8.0 | 56.9 % ± 8.8 | 66.5 % ± 6.7 | 169.9 | 7652 | 12.7 | 674 (5/5) | 4163 |
| `delays_only` | 61.7 % ± 8.7 | 45.2 % ± 6.1 | 53.6 % ± 6.4 | 65.1 % ± 6.7 | 156.5 | 7247 | 12.0 | 790 (4/5) | 4163 |
| `readout_plastic` | 96.4 % ± 4.9 | 95.5 % ± 4.8 | 96.8 % ± 5.3 | 93.8 % ± 5.5 | 117.1 | 6637 | 25.9 | 77 (5/5) | 4163 |
| `readout_binned` | 97.5 % ± 2.9 | 97.2 % ± 1.4 | 98.4 % ± 1.5 | 94.6 % ± 7.0 | 119.7 | 7721 | 24.4 | 79 (5/5) | 4163 |
| `readout_binned_delays` | 96.9 % ± 3.9 | 95.9 % ± 2.4 | 97.9 % ± 1.9 | 93.7 % ± 7.2 | 108.3 | 7362 | 23.5 | 80 (5/5) | 4163 |
| `ann_counts` | 99.9 % ± 0.2 | 99.8 % ± 0.4 | 100.0 % ± 0.0 | 99.9 % ± 0.2 | 0.0 | 262 | — | 258 (5/5) | 335 |
| `ann_raster` | 98.7 % ± 2.2 | 98.5 % ± 1.8 | 99.0 % ± 2.0 | 98.4 % ± 2.3 | 0.0 | 47318 | — | 129 (5/5) | 48175 |
| `random_policy` | 48.7 % ± 3.1 | 48.7 % ± 3.1 | 48.7 % ± 3.1 | 48.7 % ± 3.1 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `delays_only`: -0.5 pp [-6.2, 5.2], 3/2/0
- `readout_plastic`: +34.2 pp [26.7, 41.7], 5/0/0
- `readout_binned`: +35.3 pp [26.1, 44.5], 5/0/0
- `readout_binned_delays`: +34.7 pp [25.1, 44.3], 5/0/0
- `ann_counts`: +37.7 pp [25.1, 50.3], 5/0/0
- `ann_raster`: +36.5 pp [26.2, 46.8], 5/0/0

## temporal_order (temporal)

Mejor política constante: 50.0 %.

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 81.1 % ± 6.4 | 68.0 % ± 2.4 | 52.6 % ± 2.3 | 54.4 % ± 3.3 | 207.8 | 9023 | 19.0 | 392 (5/5) | 4240 |
| `delays_only` | 85.5 % ± 9.5 | 70.1 % ± 6.5 | 62.1 % ± 3.8 | 71.3 % ± 7.9 | 172.0 | 8017 | 9.9 | 410 (5/5) | 4240 |
| `readout_plastic` | 90.9 % ± 3.9 | 67.5 % ± 7.0 | 53.4 % ± 4.1 | 56.2 % ± 5.7 | 113.9 | 6857 | 27.3 | 468 (5/5) | 4240 |
| `readout_binned` | 95.6 % ± 4.1 | 72.8 % ± 10.5 | 62.3 % ± 2.7 | 56.7 % ± 2.9 | 117.8 | 7980 | 26.9 | 378 (5/5) | 4240 |
| `readout_binned_delays` | 97.9 % ± 3.6 | 86.4 % ± 6.1 | 80.6 % ± 10.3 | 80.1 % ± 7.1 | 102.4 | 7563 | 17.9 | 218 (5/5) | 4240 |
| `ann_counts` | 51.7 % ± 3.6 | 52.5 % ± 4.4 | 51.7 % ± 3.6 | 51.6 % ± 1.8 | 0.0 | 328 | — | nunca | 403 |
| `ann_raster` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 80.3 % ± 5.2 | 100.0 % ± 0.0 | 0.0 | 63048 | — | 78 (5/5) | 64147 |
| `random_policy` | 49.1 % ± 3.0 | 49.1 % ± 3.0 | 49.1 % ± 3.0 | 49.1 % ± 3.0 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `delays_only`: +4.4 pp [-4.9, 13.7], 4/1/0
- `readout_plastic`: +9.8 pp [0.3, 19.3], 5/0/0
- `readout_binned`: +14.5 pp [3.3, 25.7], 5/0/0
- `readout_binned_delays`: +16.8 pp [5.4, 28.2], 5/0/0
- `ann_counts`: -29.4 pp [-39.4, -19.4], 0/5/0
- `ann_raster`: +18.9 pp [11.0, 26.8], 5/0/0

## temporal_interval (temporal)

Mejor política constante: 50.0 %.

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 65.8 % ± 6.1 | 54.4 % ± 1.2 | 55.7 % ± 2.2 | 69.2 % ± 7.9 | 312.1 | 15522 | 11.1 | 444 (5/5) | 4240 |
| `delays_only` | 72.5 % ± 4.0 | 55.4 % ± 2.8 | 53.2 % ± 5.0 | 68.3 % ± 4.3 | 279.8 | 14684 | 10.1 | 809 (5/5) | 4240 |
| `readout_plastic` | 68.6 % ± 25.8 | 53.0 % ± 4.9 | 55.6 % ± 8.2 | 59.7 % ± 13.7 | 269.3 | 14779 | 21.8 | 500 (3/5) | 4240 |
| `readout_binned` | 66.8 % ± 14.9 | 55.6 % ± 9.2 | 56.2 % ± 9.3 | 67.3 % ± 15.8 | 208.0 | 14049 | 21.7 | 316 (4/5) | 4240 |
| `readout_binned_delays` | 72.8 % ± 20.8 | 57.8 % ± 13.2 | 56.6 % ± 9.3 | 64.3 % ± 17.4 | 218.7 | 14372 | 18.2 | 389 (3/5) | 4240 |
| `ann_counts` | 50.0 % ± 3.4 | 51.4 % ± 1.1 | 51.2 % ± 3.8 | 47.1 % ± 4.2 | 0.0 | 328 | — | nunca | 403 |
| `ann_raster` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 90.8 % ± 4.7 | 100.0 % ± 0.0 | 0.0 | 63048 | — | 59 (5/5) | 64147 |
| `random_policy` | 51.6 % ± 1.4 | 51.6 % ± 1.4 | 51.6 % ± 1.4 | 51.6 % ± 1.4 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `delays_only`: +6.7 pp [-2.1, 15.5], 4/0/1
- `readout_plastic`: +2.8 pp [-30.1, 35.7], 2/3/0
- `readout_binned`: +1.0 pp [-19.6, 21.6], 2/3/0
- `readout_binned_delays`: +7.0 pp [-16.6, 30.6], 3/2/0
- `ann_counts`: -15.8 pp [-21.3, -10.3], 0/5/0
- `ann_raster`: +34.2 pp [26.6, 41.8], 5/0/0

## Lectura

- Un intervalo de confianza que cruza 0 significa que con estas semillas no hay diferencia demostrada.
- En las tareas temporales todas las arquitecturas de pulsos reciben el mismo patrón ya formado; el codificador no interviene y la diferencia proviene de la red (retardos) y del decodificador.
- Las observaciones de SkillWorld son binarias: ahí los codificadores binario y de latencia producen el mismo tren de pulsos.
- `no_output_fraction` alto indica decisiones tomadas al azar por falta de pulsos de salida.

Tiempo total: 1458.9 s (ver timing.csv).
