# DRHEN Neural Architecture Lab — resumen

Réplicas: 5 (semillas 1–5). Episodios de entrenamiento: 300 (skill) / 1500 (lógicas y temporales). Evaluación congelada: 60 / 200 episodios por condición. Ventana de decisión: 40 ticks (skill) / 120 ticks (lógicas y temporales).

Valores: media ± desviación estándar entre semillas. Los pulsos, las operaciones y la latencia se miden en la evaluación limpia, en tiempo simulado. Operaciones = eventos sinápticos (sumas) en los cerebros de pulsos y multiplicaciones-acumulación (MAC) en los controles sin pulsos.

## Arquitecturas

| Nombre | Mecanismos |
|---|---|
| `baseline` | Frecuencia (Bernoulli) + conteo de spikes, retardo 1: cerebro DRHEN actual |
| `binary_pulse` | Tren binario regular (periodo 4, sin azar) + conteo, retardo 1 |
| `temporal_pulse` | Latencia (periodo 4) + primer disparo + retardos 1-4 / 1-8 / 1-4 |
| `delays_only` | Ablación: baseline con los retardos de temporal_pulse |
| `first_spike_only` | Ablación: baseline con decodificador de primer disparo |
| `ann_counts` | Control sin pulsos: LayerNorm-Linear-GELU-Linear (64), lee pulsos por canal; actor-crítico + Adam |
| `ann_raster` | Control sin pulsos: LayerNorm-Linear-GELU-Linear (64), lee pulsos por canal y por tick; actor-crítico + Adam |
| `random_policy` | Acción uniforme al azar (referencia) |

## navigate (skill)

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 99.7 % ± 0.7 | 97.0 % ± 3.2 | 99.7 % ± 0.7 | 100.0 % ± 0.0 | 41.0 | 1644 | 11.4 | 64 (5/5) | 4651 |
| `binary_pulse` | 87.7 % ± 15.4 | 78.0 % ± 21.4 | 91.3 % ± 11.9 | 89.0 % ± 15.3 | 30.3 | 1280 | 10.6 | 151 (5/5) | 4651 |
| `temporal_pulse` | 74.7 % ± 18.3 | 59.3 % ± 19.2 | 70.0 % ± 19.0 | 75.0 % ± 23.8 | 32.2 | 1400 | 9.0 | nunca | 4651 |
| `delays_only` | 98.0 % ± 3.0 | 89.7 % ± 17.7 | 92.7 % ± 13.8 | 98.7 % ± 3.0 | 33.7 | 1414 | 10.7 | 67 (5/5) | 4651 |
| `first_spike_only` | 95.3 % ± 7.9 | 89.3 % ± 14.7 | 91.7 % ± 13.7 | 94.0 % ± 10.1 | 50.5 | 1968 | 12.0 | 103 (5/5) | 4651 |
| `ann_counts` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 0.0 | 776 | — | 86 (5/5) | 917 |
| `ann_raster` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 0.0 | 21576 | — | 72 (5/5) | 22037 |
| `random_policy` | 35.7 % ± 4.0 | 35.7 % ± 4.0 | 35.7 % ± 4.0 | 35.7 % ± 4.0 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `binary_pulse`: -12.0 pp [-30.6, 6.6], 0/3/2
- `temporal_pulse`: -25.0 pp [-46.8, -3.2], 0/5/0
- `delays_only`: -1.7 pp [-4.6, 1.3], 0/2/3
- `first_spike_only`: -4.3 pp [-14.2, 5.5], 0/2/3
- `ann_counts`: +0.3 pp [-0.6, 1.3], 1/0/4
- `ann_raster`: +0.3 pp [-0.6, 1.3], 1/0/4

## avoid (skill)

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 87.0 % ± 2.2 | 88.0 % ± 2.2 | 87.0 % ± 3.0 | 87.3 % ± 4.8 | 47.5 | 2513 | 10.7 | 142 (5/5) | 4651 |
| `binary_pulse` | 83.3 % ± 5.9 | 77.0 % ± 10.5 | 81.7 % ± 4.2 | 83.7 % ± 4.5 | 43.7 | 2367 | 9.0 | 223 (5/5) | 4651 |
| `temporal_pulse` | 49.3 % ± 6.9 | 46.0 % ± 9.5 | 53.3 % ± 3.9 | 50.7 % ± 8.9 | 40.5 | 2340 | 8.1 | nunca | 4651 |
| `delays_only` | 86.7 % ± 3.9 | 85.7 % ± 1.5 | 84.3 % ± 4.2 | 88.0 % ± 3.2 | 42.8 | 2347 | 9.8 | 164 (4/5) | 4651 |
| `first_spike_only` | 83.3 % ± 4.9 | 76.7 % ± 5.7 | 78.0 % ± 6.2 | 81.7 % ± 3.7 | 51.3 | 2635 | 10.7 | 220 (2/5) | 4651 |
| `ann_counts` | 95.3 % ± 2.2 | 95.0 % ± 2.6 | 94.0 % ± 1.9 | 93.0 % ± 2.5 | 0.0 | 776 | — | 182 (5/5) | 917 |
| `ann_raster` | 92.7 % ± 1.9 | 92.7 % ± 3.5 | 93.3 % ± 4.7 | 92.7 % ± 3.5 | 0.0 | 21576 | — | 134 (5/5) | 22037 |
| `random_policy` | 28.3 % ± 7.8 | 28.3 % ± 7.8 | 28.3 % ± 7.8 | 28.3 % ± 7.8 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `binary_pulse`: -3.7 pp [-10.6, 3.3], 2/3/0
- `temporal_pulse`: -37.7 pp [-46.8, -28.6], 0/5/0
- `delays_only`: -0.3 pp [-5.7, 5.0], 3/2/0
- `first_spike_only`: -3.7 pp [-7.4, 0.0], 0/4/1
- `ann_counts`: +8.3 pp [3.1, 13.6], 5/0/0
- `ann_raster`: +5.7 pp [1.4, 10.0], 5/0/0

## collect_return (skill)

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 86.0 % ± 4.5 | 75.3 % ± 4.0 | 81.3 % ± 2.7 | 86.0 % ± 6.4 | 49.2 | 2560 | 10.6 | 137 (5/5) | 4651 |
| `binary_pulse` | 72.0 % ± 18.2 | 54.7 % ± 25.7 | 64.3 % ± 21.5 | 74.3 % ± 15.1 | 53.5 | 2676 | 9.3 | 234 (3/5) | 4651 |
| `temporal_pulse` | 28.7 % ± 6.6 | 21.7 % ± 8.6 | 33.3 % ± 10.3 | 32.3 % ± 8.6 | 46.9 | 2519 | 7.9 | nunca | 4651 |
| `delays_only` | 78.0 % ± 7.4 | 75.3 % ± 11.6 | 77.3 % ± 11.5 | 82.0 % ± 3.6 | 46.8 | 2484 | 10.2 | 216 (4/5) | 4651 |
| `first_spike_only` | 59.0 % ± 20.4 | 46.7 % ± 19.5 | 51.3 % ± 20.1 | 62.7 % ± 17.7 | 60.7 | 2927 | 10.3 | 204 (2/5) | 4651 |
| `ann_counts` | 91.0 % ± 2.8 | 90.0 % ± 3.3 | 90.3 % ± 1.4 | 91.0 % ± 1.9 | 0.0 | 776 | — | 255 (5/5) | 917 |
| `ann_raster` | 91.3 % ± 3.6 | 89.7 % ± 1.8 | 90.0 % ± 2.4 | 91.0 % ± 4.3 | 0.0 | 21576 | — | 174 (5/5) | 22037 |
| `random_policy` | 10.3 % ± 3.4 | 10.3 % ± 3.4 | 10.3 % ± 3.4 | 10.3 % ± 3.4 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `binary_pulse`: -14.0 pp [-31.5, 3.5], 0/4/1
- `temporal_pulse`: -57.3 pp [-62.9, -51.7], 0/5/0
- `delays_only`: -8.0 pp [-16.3, 0.3], 0/4/1
- `first_spike_only`: -27.0 pp [-49.9, -4.1], 0/5/0
- `ann_counts`: +5.0 pp [-0.7, 10.7], 4/0/1
- `ann_raster`: +5.3 pp [-0.8, 11.4], 5/0/0

## moving_hazard (skill)

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 84.7 % ± 13.5 | 73.3 % ± 20.4 | 81.0 % ± 14.7 | 81.0 % ± 19.3 | 49.7 | 2585 | 10.0 | 197 (5/5) | 4651 |
| `binary_pulse` | 80.3 % ± 10.1 | 73.0 % ± 9.1 | 84.3 % ± 9.2 | 87.0 % ± 4.8 | 43.4 | 2363 | 8.9 | 212 (2/5) | 4651 |
| `temporal_pulse` | 48.0 % ± 8.9 | 45.3 % ± 9.1 | 45.0 % ± 9.5 | 49.3 % ± 9.8 | 47.0 | 2511 | 7.0 | nunca | 4651 |
| `delays_only` | 86.7 % ± 9.9 | 75.0 % ± 15.2 | 81.7 % ± 12.0 | 83.3 % ± 14.7 | 42.5 | 2349 | 10.1 | 194 (5/5) | 4651 |
| `first_spike_only` | 74.3 % ± 6.4 | 60.7 % ± 12.7 | 69.7 % ± 13.3 | 78.0 % ± 4.6 | 49.8 | 2603 | 10.3 | 267 (4/5) | 4651 |
| `ann_counts` | 94.7 % ± 3.0 | 94.3 % ± 2.2 | 94.7 % ± 2.7 | 96.3 % ± 2.7 | 0.0 | 776 | — | 187 (5/5) | 917 |
| `ann_raster` | 93.7 % ± 2.7 | 93.3 % ± 3.9 | 93.3 % ± 3.9 | 94.7 % ± 2.5 | 0.0 | 21576 | — | 143 (5/5) | 22037 |
| `random_policy` | 32.7 % ± 5.1 | 32.7 % ± 5.1 | 32.7 % ± 5.1 | 32.7 % ± 5.1 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `binary_pulse`: -4.3 pp [-25.2, 16.5], 2/3/0
- `temporal_pulse`: -36.7 pp [-63.4, -10.0], 0/4/1
- `delays_only`: +2.0 pp [-18.5, 22.5], 4/1/0
- `first_spike_only`: -10.3 pp [-29.7, 9.0], 1/4/0
- `ann_counts`: +10.0 pp [-7.6, 27.6], 5/0/0
- `ann_raster`: +9.0 pp [-8.3, 26.3], 4/1/0

## and (logic)

Mejor política constante: 75.0 %.

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 78.1 % ± 11.5 | 70.8 % ± 10.2 | 78.3 % ± 8.8 | 80.0 % ± 11.6 | 127.0 | 5540 | 22.2 | 470 (5/5) | 4105 |
| `binary_pulse` | 76.7 % ± 15.0 | 63.4 % ± 8.2 | 74.0 % ± 12.0 | 75.3 % ± 17.6 | 83.7 | 4187 | 20.6 | 689 (5/5) | 4105 |
| `temporal_pulse` | 55.1 % ± 2.7 | 49.9 % ± 3.6 | 55.3 % ± 2.1 | 53.2 % ± 4.7 | 63.7 | 3610 | 20.3 | nunca | 4105 |
| `delays_only` | 73.9 % ± 10.5 | 61.5 % ± 10.7 | 67.3 % ± 8.3 | 74.2 % ± 12.3 | 105.0 | 4869 | 20.4 | 897 (5/5) | 4105 |
| `first_spike_only` | 64.7 % ± 6.9 | 60.1 % ± 7.2 | 64.8 % ± 6.1 | 65.3 % ± 6.9 | 124.4 | 5486 | 22.0 | 827 (3/5) | 4105 |
| `ann_counts` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 0.0 | 388 | — | 144 (5/5) | 523 |
| `ann_raster` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 0.0 | 31588 | — | 87 (5/5) | 32203 |
| `random_policy` | 51.9 % ± 2.3 | 51.9 % ± 2.3 | 51.9 % ± 2.3 | 51.9 % ± 2.3 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `binary_pulse`: -1.4 pp [-8.3, 5.5], 1/4/0
- `temporal_pulse`: -23.0 pp [-36.7, -9.3], 0/5/0
- `delays_only`: -4.2 pp [-9.7, 1.3], 1/4/0
- `first_spike_only`: -13.4 pp [-21.4, -5.4], 0/5/0
- `ann_counts`: +21.9 pp [7.7, 36.1], 5/0/0
- `ann_raster`: +21.9 pp [7.7, 36.1], 5/0/0

## or (logic)

Mejor política constante: 75.0 %.

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 70.6 % ± 4.3 | 63.6 % ± 4.2 | 67.3 % ± 6.1 | 72.4 % ± 4.2 | 142.8 | 6017 | 25.3 | 463 (5/5) | 4105 |
| `binary_pulse` | 78.2 % ± 7.6 | 61.1 % ± 8.1 | 75.2 % ± 5.3 | 77.7 % ± 7.8 | 86.3 | 4284 | 20.5 | 1010 (5/5) | 4105 |
| `temporal_pulse` | 54.0 % ± 2.3 | 54.3 % ± 1.8 | 53.3 % ± 3.2 | 55.9 % ± 2.8 | 67.4 | 3726 | 20.0 | nunca | 4105 |
| `delays_only` | 72.0 % ± 10.6 | 62.6 % ± 10.1 | 67.5 % ± 9.8 | 74.5 % ± 10.1 | 110.6 | 5014 | 23.0 | 801 (4/5) | 4105 |
| `first_spike_only` | 61.3 % ± 11.3 | 55.9 % ± 10.9 | 57.8 % ± 12.4 | 59.2 % ± 11.5 | 128.9 | 5581 | 24.9 | 1154 (2/5) | 4105 |
| `ann_counts` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 0.0 | 388 | — | 132 (5/5) | 523 |
| `ann_raster` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 0.0 | 31588 | — | 81 (5/5) | 32203 |
| `random_policy` | 47.7 % ± 4.1 | 47.7 % ± 4.1 | 47.7 % ± 4.1 | 47.7 % ± 4.1 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `binary_pulse`: +7.6 pp [2.5, 12.7], 5/0/0
- `temporal_pulse`: -16.6 pp [-23.5, -9.7], 0/5/0
- `delays_only`: +1.4 pp [-8.0, 10.8], 2/3/0
- `first_spike_only`: -9.3 pp [-21.0, 2.4], 1/4/0
- `ann_counts`: +29.4 pp [24.1, 34.7], 5/0/0
- `ann_raster`: +29.4 pp [24.1, 34.7], 5/0/0

## nand (logic)

Mejor política constante: 75.0 %.

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 73.3 % ± 6.5 | 65.2 % ± 11.6 | 71.5 % ± 8.6 | 72.9 % ± 6.3 | 129.1 | 5600 | 25.0 | 442 (5/5) | 4105 |
| `binary_pulse` | 79.8 % ± 11.9 | 68.3 % ± 12.6 | 78.5 % ± 12.9 | 78.8 % ± 11.5 | 91.8 | 4426 | 21.0 | 523 (5/5) | 4105 |
| `temporal_pulse` | 48.2 % ± 3.8 | 48.7 % ± 2.5 | 52.4 % ± 1.1 | 50.6 % ± 3.0 | 68.3 | 3743 | 18.7 | nunca | 4105 |
| `delays_only` | 71.9 % ± 11.8 | 60.0 % ± 14.9 | 67.1 % ± 14.1 | 72.8 % ± 12.2 | 106.5 | 4892 | 20.4 | 754 (5/5) | 4105 |
| `first_spike_only` | 61.3 % ± 11.3 | 58.6 % ± 13.9 | 58.9 % ± 10.2 | 60.7 % ± 10.6 | 128.9 | 5575 | 23.7 | 1228 (4/5) | 4105 |
| `ann_counts` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 0.0 | 388 | — | 134 (5/5) | 523 |
| `ann_raster` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 0.0 | 31588 | — | 102 (5/5) | 32203 |
| `random_policy` | 48.9 % ± 3.7 | 48.9 % ± 3.7 | 48.9 % ± 3.7 | 48.9 % ± 3.7 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `binary_pulse`: +6.5 pp [-2.1, 15.1], 4/1/0
- `temporal_pulse`: -25.1 pp [-29.9, -20.3], 0/5/0
- `delays_only`: -1.4 pp [-9.5, 6.7], 2/3/0
- `first_spike_only`: -12.0 pp [-21.7, -2.3], 1/4/0
- `ann_counts`: +26.7 pp [18.6, 34.8], 5/0/0
- `ann_raster`: +26.7 pp [18.6, 34.8], 5/0/0

## not (logic)

Mejor política constante: 50.0 %.

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 97.6 % ± 2.1 | 88.0 % ± 4.9 | 93.5 % ± 3.7 | 98.8 % ± 1.3 | 101.2 | 3703 | 32.5 | 141 (5/5) | 4039 |
| `binary_pulse` | 88.0 % ± 6.6 | 61.8 % ± 4.1 | 95.6 % ± 2.0 | 94.6 % ± 1.8 | 48.6 | 2186 | 25.2 | 349 (5/5) | 4039 |
| `temporal_pulse` | 58.8 % ± 2.9 | 53.9 % ± 3.7 | 59.6 % ± 3.6 | 58.8 % ± 4.7 | 38.0 | 1852 | 20.3 | 1443 (1/5) | 4039 |
| `delays_only` | 96.8 % ± 1.4 | 89.3 % ± 3.3 | 93.0 % ± 2.2 | 97.7 % ± 0.9 | 86.2 | 3235 | 26.5 | 199 (5/5) | 4039 |
| `first_spike_only` | 89.5 % ± 7.3 | 85.7 % ± 6.2 | 89.8 % ± 5.6 | 91.1 % ± 2.6 | 103.7 | 3766 | 31.7 | 453 (5/5) | 4039 |
| `ann_counts` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 0.0 | 258 | — | 79 (5/5) | 391 |
| `ann_raster` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 0.0 | 15858 | — | 73 (5/5) | 16231 |
| `random_policy` | 48.5 % ± 4.8 | 48.5 % ± 4.8 | 48.5 % ± 4.8 | 48.5 % ± 4.8 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `binary_pulse`: -9.6 pp [-16.0, -3.2], 0/5/0
- `temporal_pulse`: -38.8 pp [-43.6, -34.0], 0/5/0
- `delays_only`: -0.8 pp [-2.9, 1.3], 1/3/1
- `first_spike_only`: -8.1 pp [-16.1, -0.1], 0/5/0
- `ann_counts`: +2.4 pp [-0.2, 5.0], 5/0/0
- `ann_raster`: +2.4 pp [-0.2, 5.0], 5/0/0

## xor (logic)

Mejor política constante: 50.0 %.

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 74.9 % ± 4.5 | 69.9 % ± 4.6 | 74.5 % ± 4.8 | 71.3 % ± 7.2 | 104.0 | 4883 | 25.6 | 970 (5/5) | 4105 |
| `binary_pulse` | 82.9 % ± 7.1 | 76.1 % ± 6.9 | 81.1 % ± 6.3 | 77.4 % ± 7.7 | 93.3 | 4464 | 20.4 | 722 (5/5) | 4105 |
| `temporal_pulse` | 55.8 % ± 5.0 | 51.6 % ± 2.6 | 54.9 % ± 2.9 | 53.8 % ± 6.6 | 69.8 | 3793 | 19.8 | nunca | 4105 |
| `delays_only` | 68.8 % ± 3.6 | 62.2 % ± 1.6 | 66.5 % ± 3.6 | 66.5 % ± 5.4 | 82.1 | 4215 | 19.7 | 1148 (3/5) | 4105 |
| `first_spike_only` | 59.8 % ± 2.4 | 59.5 % ± 5.5 | 63.8 % ± 3.8 | 56.8 % ± 3.3 | 96.2 | 4646 | 22.6 | nunca | 4105 |
| `ann_counts` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 0.0 | 388 | — | 286 (5/5) | 523 |
| `ann_raster` | 99.6 % ± 0.9 | 98.8 % ± 2.7 | 98.7 % ± 2.9 | 99.5 % ± 1.1 | 0.0 | 31588 | — | 181 (5/5) | 32203 |
| `random_policy` | 47.8 % ± 4.2 | 47.8 % ± 4.2 | 47.8 % ± 4.2 | 47.8 % ± 4.2 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `binary_pulse`: +8.0 pp [1.4, 14.6], 5/0/0
- `temporal_pulse`: -19.1 pp [-28.6, -9.6], 0/5/0
- `delays_only`: -6.1 pp [-11.0, -1.2], 0/5/0
- `first_spike_only`: -15.1 pp [-20.4, -9.8], 0/5/0
- `ann_counts`: +25.1 pp [19.5, 30.7], 5/0/0
- `ann_raster`: +24.7 pp [20.0, 29.4], 5/0/0

## xor_and (logic)

Mejor política constante: 75.0 %.

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 60.1 % ± 5.4 | 47.3 % ± 5.9 | 54.7 % ± 6.2 | 62.5 % ± 7.0 | 134.9 | 6804 | 23.9 | 1110 (3/5) | 4163 |
| `binary_pulse` | 69.1 % ± 7.7 | 59.1 % ± 5.9 | 66.1 % ± 7.6 | 71.1 % ± 5.5 | 105.1 | 5867 | 19.7 | 1325 (3/5) | 4163 |
| `temporal_pulse` | 51.4 % ± 2.9 | 52.3 % ± 3.4 | 53.3 % ± 3.2 | 53.7 % ± 2.1 | 79.6 | 5133 | 19.1 | nunca | 4163 |
| `delays_only` | 54.2 % ± 7.3 | 43.8 % ± 4.6 | 47.5 % ± 6.9 | 59.3 % ± 5.9 | 117.3 | 6254 | 21.1 | 812 (3/5) | 4163 |
| `first_spike_only` | 50.6 % ± 8.4 | 46.0 % ± 8.7 | 47.8 % ± 7.5 | 52.6 % ± 8.6 | 126.4 | 6530 | 23.2 | nunca | 4163 |
| `ann_counts` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 0.0 | 518 | — | 237 (5/5) | 655 |
| `ann_raster` | 98.7 % ± 2.2 | 98.5 % ± 1.8 | 99.0 % ± 2.0 | 98.4 % ± 2.3 | 0.0 | 47318 | — | 129 (5/5) | 48175 |
| `random_policy` | 48.7 % ± 3.1 | 48.7 % ± 3.1 | 48.7 % ± 3.1 | 48.7 % ± 3.1 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `binary_pulse`: +9.0 pp [2.7, 15.3], 5/0/0
- `temporal_pulse`: -8.7 pp [-15.3, -2.1], 0/5/0
- `delays_only`: -5.9 pp [-15.4, 3.6], 1/4/0
- `first_spike_only`: -9.5 pp [-14.0, -5.0], 0/5/0
- `ann_counts`: +39.9 pp [33.2, 46.6], 5/0/0
- `ann_raster`: +38.6 pp [33.7, 43.5], 5/0/0

## temporal_order (temporal)

Mejor política constante: 50.0 %.

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 81.9 % ± 3.0 | 53.2 % ± 2.7 | 53.0 % ± 4.6 | 52.0 % ± 6.1 | 118.8 | 6655 | 26.5 | 579 (5/5) | 4240 |
| `binary_pulse` | 81.9 % ± 3.0 | 53.2 % ± 2.7 | 53.0 % ± 4.6 | 52.0 % ± 6.1 | 118.8 | 6655 | 26.5 | 579 (5/5) | 4240 |
| `temporal_pulse` | 59.3 % ± 2.7 | 52.8 % ± 3.2 | 54.8 % ± 1.9 | 52.6 % ± 2.1 | 102.4 | 6169 | 18.5 | 1244 (2/5) | 4240 |
| `delays_only` | 80.5 % ± 1.8 | 56.6 % ± 4.7 | 60.0 % ± 2.2 | 62.9 % ± 3.4 | 105.3 | 6240 | 17.0 | 600 (5/5) | 4240 |
| `first_spike_only` | 59.2 % ± 6.5 | 48.9 % ± 3.0 | 44.9 % ± 1.7 | 45.2 % ± 5.4 | 113.1 | 6510 | 29.2 | 1389 (2/5) | 4240 |
| `ann_counts` | 51.7 % ± 3.6 | 51.8 % ± 2.9 | 51.7 % ± 3.6 | 51.6 % ± 5.0 | 0.0 | 648 | — | nunca | 787 |
| `ann_raster` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 80.3 % ± 5.2 | 100.0 % ± 0.0 | 0.0 | 63048 | — | 78 (5/5) | 64147 |
| `random_policy` | 49.1 % ± 3.0 | 49.1 % ± 3.0 | 49.1 % ± 3.0 | 49.1 % ± 3.0 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `binary_pulse`: +0.0 pp [0.0, 0.0], 0/0/5
- `temporal_pulse`: -22.6 pp [-27.9, -17.3], 0/5/0
- `delays_only`: -1.4 pp [-5.8, 3.0], 2/3/0
- `first_spike_only`: -22.7 pp [-33.6, -11.8], 0/5/0
- `ann_counts`: -30.2 pp [-35.3, -25.1], 0/5/0
- `ann_raster`: +18.1 pp [14.4, 21.8], 5/0/0

## temporal_interval (temporal)

Mejor política constante: 50.0 %.

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 66.5 % ± 4.0 | 52.0 % ± 1.2 | 54.2 % ± 5.2 | 57.2 % ± 5.0 | 309.1 | 15708 | 18.9 | 1187 (3/5) | 4240 |
| `binary_pulse` | 66.5 % ± 4.0 | 52.0 % ± 1.2 | 54.2 % ± 5.2 | 57.2 % ± 5.0 | 309.1 | 15708 | 18.9 | 1187 (3/5) | 4240 |
| `temporal_pulse` | 58.1 % ± 4.5 | 52.9 % ± 2.8 | 53.9 % ± 3.3 | 55.5 % ± 2.6 | 231.6 | 13329 | 17.6 | 1417 (1/5) | 4240 |
| `delays_only` | 60.1 % ± 4.1 | 55.8 % ± 3.8 | 52.6 % ± 3.5 | 57.3 % ± 4.3 | 243.2 | 13726 | 17.0 | 1376 (1/5) | 4240 |
| `first_spike_only` | 60.4 % ± 3.0 | 54.8 % ± 4.1 | 56.4 % ± 4.4 | 57.1 % ± 2.9 | 295.0 | 15270 | 18.9 | nunca | 4240 |
| `ann_counts` | 50.0 % ± 3.4 | 49.5 % ± 1.6 | 49.5 % ± 3.3 | 51.7 % ± 4.3 | 0.0 | 648 | — | nunca | 787 |
| `ann_raster` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 90.8 % ± 4.7 | 100.0 % ± 0.0 | 0.0 | 63048 | — | 59 (5/5) | 64147 |
| `random_policy` | 51.6 % ± 1.4 | 51.6 % ± 1.4 | 51.6 % ± 1.4 | 51.6 % ± 1.4 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `binary_pulse`: +0.0 pp [0.0, 0.0], 0/0/5
- `temporal_pulse`: -8.4 pp [-12.5, -4.3], 0/5/0
- `delays_only`: -6.4 pp [-14.2, 1.4], 1/4/0
- `first_spike_only`: -6.1 pp [-9.5, -2.7], 0/5/0
- `ann_counts`: -16.5 pp [-24.2, -8.8], 0/5/0
- `ann_raster`: +33.5 pp [28.5, 38.5], 5/0/0

## Lectura

- Un intervalo de confianza que cruza 0 significa que con estas semillas no hay diferencia demostrada.
- En las tareas temporales todas las arquitecturas de pulsos reciben el mismo patrón ya formado; el codificador no interviene y la diferencia proviene de la red (retardos) y del decodificador.
- Las observaciones de SkillWorld son binarias: ahí los codificadores binario y de latencia producen el mismo tren de pulsos.
- `no_output_fraction` alto indica decisiones tomadas al azar por falta de pulsos de salida.

Tiempo total: 1771.3 s (ver timing.csv).
