# DRHEN Neural Architecture Lab — resumen

Réplicas: 5 (semillas 1–5). Episodios de entrenamiento: 300 (skill) / 1500 (lógicas y temporales). Evaluación congelada: 60 / 200 episodios por condición. Ventana de decisión: 40 ticks (skill) / 120 ticks (lógicas y temporales).

Valores: media ± desviación estándar entre semillas. Los pulsos, las operaciones y la latencia se miden en la evaluación limpia, en tiempo simulado. Operaciones = eventos sinápticos (sumas) en los cerebros de pulsos y multiplicaciones-acumulación (MAC) en los controles sin pulsos.

## Arquitecturas

| Nombre | Mecanismos |
|---|---|
| `baseline` | Frecuencia (Bernoulli) + conteo de spikes, retardo 1: cerebro DRHEN actual |
| `binary_pulse` | Tren binario regular (periodo 4, sin azar) + conteo, retardo 1 |
| `delays_only` | Ablación: baseline con los retardos de temporal_pulse |
| `first_spike_only` | Ablación: baseline con decodificador de primer disparo |
| `temporal_pulse` | Latencia (periodo 4) + primer disparo + retardos 1-4 / 1-8 / 1-4 |
| `readout_reservoir` | Red de pulsos fija (reservorio) + capa de lectura entrenada sobre los pulsos de todas las neuronas |
| `readout_plastic` | Red de pulsos que sigue aprendiendo (crédito enrutado a la acción leída) + capa de lectura entrenada |
| `baseline_noisytrain` | Frecuencia (Bernoulli) + conteo de spikes, retardo 1: cerebro DRHEN actual; entrenado perdiendo el 20 % de los pulsos |
| `binary_pulse_noisytrain` | Tren binario regular (periodo 4, sin azar) + conteo, retardo 1; entrenado perdiendo el 20 % de los pulsos |
| `ann_counts` | Control sin pulsos: LayerNorm-Linear-GELU-Linear (64), lee pulsos por canal; actor-crítico + Adam |
| `ann_raster` | Control sin pulsos: LayerNorm-Linear-GELU-Linear (64), lee pulsos por canal y por tick; actor-crítico + Adam |
| `random_policy` | Acción uniforme al azar (referencia) |

## navigate (skill)

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 56.5 | 1975 | 7.8 | 50 (5/5) | 4651 |
| `binary_pulse` | 94.0 % ± 8.5 | 84.7 % ± 16.3 | 96.7 % ± 4.7 | 96.7 % ± 3.5 | 52.1 | 1807 | 6.4 | 76 (5/5) | 4651 |
| `delays_only` | 97.7 % ± 2.2 | 75.7 % ± 21.6 | 87.7 % ± 11.4 | 91.0 % ± 12.7 | 46.3 | 1614 | 6.4 | 51 (5/5) | 4651 |
| `first_spike_only` | 95.3 % ± 7.9 | 89.3 % ± 14.7 | 91.7 % ± 13.7 | 94.0 % ± 10.1 | 50.5 | 1968 | 12.0 | 103 (5/5) | 4651 |
| `temporal_pulse` | 78.0 % ± 19.7 | 58.3 % ± 30.0 | 74.0 % ± 23.4 | 75.3 % ± 23.0 | 25.9 | 1215 | 9.5 | 226 (3/5) | 4651 |
| `readout_reservoir` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 57.8 | 2747 | 6.2 | 113 (5/5) | 4651 |
| `readout_plastic` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 38.3 | 2281 | 11.2 | 75 (5/5) | 4651 |
| `baseline_noisytrain` | 99.7 % ± 0.7 | 99.0 % ± 2.2 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 73.6 | 2446 | 6.9 | 51 (5/5) | 4651 |
| `binary_pulse_noisytrain` | 99.7 % ± 0.7 | 97.3 % ± 3.8 | 100.0 % ± 0.0 | 94.7 % ± 8.7 | 86.6 | 2737 | 5.5 | 57 (5/5) | 4651 |
| `ann_counts` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 0.0 | 392 | — | 121 (5/5) | 469 |
| `ann_raster` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 0.0 | 21576 | — | 72 (5/5) | 22037 |
| `random_policy` | 35.7 % ± 4.0 | 35.7 % ± 4.0 | 35.7 % ± 4.0 | 35.7 % ± 4.0 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `binary_pulse`: -6.0 pp [-16.6, 4.6], 0/2/3
- `delays_only`: -2.3 pp [-5.1, 0.4], 0/3/2
- `first_spike_only`: -4.7 pp [-14.5, 5.2], 0/2/3
- `temporal_pulse`: -22.0 pp [-46.5, 2.5], 0/4/1
- `readout_reservoir`: +0.0 pp [0.0, 0.0], 0/0/5
- `readout_plastic`: +0.0 pp [0.0, 0.0], 0/0/5
- `baseline_noisytrain`: -0.3 pp [-1.3, 0.6], 0/1/4
- `binary_pulse_noisytrain`: -0.3 pp [-1.3, 0.6], 0/1/4
- `ann_counts`: +0.0 pp [0.0, 0.0], 0/0/5
- `ann_raster`: +0.0 pp [0.0, 0.0], 0/0/5

## avoid (skill)

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 90.3 % ± 2.2 | 90.0 % ± 4.2 | 89.3 % ± 3.8 | 90.3 % ± 1.8 | 67.1 | 2996 | 6.8 | 86 (5/5) | 4651 |
| `binary_pulse` | 92.0 % ± 3.6 | 84.7 % ± 10.6 | 88.7 % ± 3.2 | 89.3 % ± 2.8 | 72.2 | 3127 | 6.1 | 217 (5/5) | 4651 |
| `delays_only` | 87.0 % ± 4.1 | 76.3 % ± 12.8 | 80.3 % ± 9.7 | 80.3 % ± 7.4 | 61.9 | 2817 | 5.5 | 159 (5/5) | 4651 |
| `first_spike_only` | 83.3 % ± 4.9 | 76.7 % ± 5.7 | 78.0 % ± 6.2 | 81.7 % ± 3.7 | 51.3 | 2635 | 10.7 | 220 (2/5) | 4651 |
| `temporal_pulse` | 56.0 % ± 14.3 | 56.7 % ± 11.1 | 56.3 % ± 17.9 | 57.7 % ± 14.1 | 44.4 | 2427 | 8.1 | nunca | 4651 |
| `readout_reservoir` | 93.3 % ± 3.5 | 93.0 % ± 5.1 | 92.7 % ± 2.2 | 90.3 % ± 2.5 | 106.4 | 4812 | 4.0 | 239 (5/5) | 4651 |
| `readout_plastic` | 92.3 % ± 2.5 | 92.7 % ± 2.5 | 92.0 % ± 3.0 | 93.3 % ± 2.0 | 41.1 | 3030 | 10.5 | 124 (5/5) | 4651 |
| `baseline_noisytrain` | 91.0 % ± 2.5 | 93.0 % ± 2.2 | 93.0 % ± 3.2 | 93.3 % ± 1.7 | 85.2 | 3478 | 5.9 | 87 (5/5) | 4651 |
| `binary_pulse_noisytrain` | 92.0 % ± 3.0 | 89.7 % ± 5.1 | 91.7 % ± 2.0 | 89.7 % ± 4.1 | 93.5 | 3724 | 4.9 | 180 (5/5) | 4651 |
| `ann_counts` | 94.0 % ± 3.5 | 94.0 % ± 2.5 | 93.7 % ± 2.5 | 93.0 % ± 3.8 | 0.0 | 392 | — | 246 (5/5) | 469 |
| `ann_raster` | 92.7 % ± 1.9 | 92.7 % ± 3.5 | 93.3 % ± 4.7 | 92.7 % ± 3.5 | 0.0 | 21576 | — | 134 (5/5) | 22037 |
| `random_policy` | 28.3 % ± 7.8 | 28.3 % ± 7.8 | 28.3 % ± 7.8 | 28.3 % ± 7.8 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `binary_pulse`: +1.7 pp [-3.6, 6.9], 4/1/0
- `delays_only`: -3.3 pp [-8.2, 1.5], 1/4/0
- `first_spike_only`: -7.0 pp [-13.8, -0.2], 0/5/0
- `temporal_pulse`: -34.3 pp [-51.7, -16.9], 0/5/0
- `readout_reservoir`: +3.0 pp [-3.8, 9.8], 3/1/1
- `readout_plastic`: +2.0 pp [-2.5, 6.5], 4/1/0
- `baseline_noisytrain`: +0.7 pp [-4.3, 5.6], 3/2/0
- `binary_pulse_noisytrain`: +1.7 pp [-2.7, 6.1], 3/1/1
- `ann_counts`: +3.7 pp [-2.6, 9.9], 4/1/0
- `ann_raster`: +2.3 pp [-2.0, 6.6], 4/1/0

## collect_return (skill)

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 86.7 % ± 2.4 | 78.0 % ± 8.3 | 85.0 % ± 2.4 | 85.3 % ± 1.8 | 65.1 | 2949 | 6.9 | 80 (5/5) | 4651 |
| `binary_pulse` | 83.0 % ± 11.3 | 76.7 % ± 22.7 | 83.3 % ± 15.9 | 82.7 % ± 15.5 | 70.5 | 3053 | 5.4 | 196 (4/5) | 4651 |
| `delays_only` | 78.0 % ± 21.4 | 68.7 % ± 28.4 | 71.7 % ± 25.3 | 75.7 % ± 23.4 | 56.2 | 2651 | 5.6 | 125 (5/5) | 4651 |
| `first_spike_only` | 59.0 % ± 20.4 | 46.7 % ± 19.5 | 51.3 % ± 20.1 | 62.7 % ± 17.7 | 60.7 | 2927 | 10.3 | 204 (2/5) | 4651 |
| `temporal_pulse` | 37.0 % ± 9.7 | 32.0 % ± 10.2 | 41.3 % ± 10.3 | 43.3 % ± 13.8 | 49.6 | 2601 | 7.9 | nunca | 4651 |
| `readout_reservoir` | 90.7 % ± 3.0 | 90.7 % ± 2.2 | 90.0 % ± 5.0 | 88.3 % ± 2.9 | 107.8 | 4858 | 3.7 | 288 (2/5) | 4651 |
| `readout_plastic` | 89.7 % ± 2.5 | 86.7 % ± 3.5 | 89.7 % ± 2.5 | 89.0 % ± 0.9 | 46.0 | 3185 | 10.4 | 153 (5/5) | 4651 |
| `baseline_noisytrain` | 88.7 % ± 3.0 | 87.3 % ± 2.2 | 88.7 % ± 4.3 | 89.3 % ± 1.5 | 87.3 | 3545 | 5.6 | 81 (5/5) | 4651 |
| `binary_pulse_noisytrain` | 90.0 % ± 2.0 | 88.3 % ± 4.2 | 90.0 % ± 3.3 | 88.0 % ± 4.0 | 89.4 | 3623 | 5.2 | 139 (5/5) | 4651 |
| `ann_counts` | 83.0 % ± 19.6 | 81.7 % ± 22.5 | 82.3 % ± 21.0 | 81.0 % ± 22.3 | 0.0 | 392 | — | 297 (1/5) | 469 |
| `ann_raster` | 91.3 % ± 3.6 | 89.7 % ± 1.8 | 90.0 % ± 2.4 | 91.0 % ± 4.3 | 0.0 | 21576 | — | 174 (5/5) | 22037 |
| `random_policy` | 10.3 % ± 3.4 | 10.3 % ± 3.4 | 10.3 % ± 3.4 | 10.3 % ± 3.4 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `binary_pulse`: -3.7 pp [-19.4, 12.1], 3/2/0
- `delays_only`: -8.7 pp [-34.4, 17.1], 2/3/0
- `first_spike_only`: -27.7 pp [-55.6, 0.3], 0/5/0
- `temporal_pulse`: -49.7 pp [-63.3, -36.0], 0/5/0
- `readout_reservoir`: +4.0 pp [-0.0, 8.0], 4/0/1
- `readout_plastic`: +3.0 pp [-1.0, 7.0], 4/1/0
- `baseline_noisytrain`: +2.0 pp [-1.7, 5.7], 4/1/0
- `binary_pulse_noisytrain`: +3.3 pp [-0.5, 7.2], 4/1/0
- `ann_counts`: -3.7 pp [-29.2, 21.9], 4/1/0
- `ann_raster`: +4.7 pp [-0.3, 9.6], 4/0/1

## moving_hazard (skill)

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 85.7 % ± 20.0 | 80.0 % ± 20.8 | 79.3 % ± 22.3 | 82.7 % ± 23.9 | 74.6 | 3235 | 6.3 | 84 (5/5) | 4651 |
| `binary_pulse` | 66.0 % ± 22.0 | 61.7 % ± 21.5 | 65.3 % ± 23.2 | 69.7 % ± 20.9 | 70.3 | 3084 | 5.3 | 207 (5/5) | 4651 |
| `delays_only` | 80.7 % ± 14.5 | 77.7 % ± 19.3 | 80.7 % ± 13.3 | 79.0 % ± 8.9 | 67.8 | 2971 | 5.0 | 187 (5/5) | 4651 |
| `first_spike_only` | 74.3 % ± 6.4 | 60.7 % ± 12.7 | 69.7 % ± 13.3 | 78.0 % ± 4.6 | 49.8 | 2603 | 10.3 | 267 (4/5) | 4651 |
| `temporal_pulse` | 64.0 % ± 11.7 | 52.3 % ± 11.9 | 59.7 % ± 7.5 | 61.0 % ± 6.9 | 42.6 | 2379 | 7.9 | nunca | 4651 |
| `readout_reservoir` | 92.0 % ± 2.2 | 94.7 % ± 2.2 | 93.7 % ± 2.7 | 95.0 % ± 2.6 | 106.7 | 4810 | 4.1 | 195 (5/5) | 4651 |
| `readout_plastic` | 91.3 % ± 2.5 | 92.0 % ± 2.7 | 91.7 % ± 3.3 | 92.7 % ± 4.3 | 44.8 | 3149 | 10.3 | 143 (5/5) | 4651 |
| `baseline_noisytrain` | 85.7 % ± 6.9 | 85.0 % ± 9.6 | 87.7 % ± 8.7 | 86.7 % ± 7.7 | 90.7 | 3607 | 5.5 | 81 (5/5) | 4651 |
| `binary_pulse_noisytrain` | 90.7 % ± 3.5 | 90.0 % ± 6.2 | 94.0 % ± 2.5 | 89.3 % ± 1.9 | 93.4 | 3732 | 4.8 | 168 (4/5) | 4651 |
| `ann_counts` | 95.7 % ± 1.9 | 95.7 % ± 3.0 | 97.3 % ± 1.5 | 94.7 % ± 3.0 | 0.0 | 392 | — | 250 (5/5) | 469 |
| `ann_raster` | 93.7 % ± 2.7 | 93.3 % ± 3.9 | 93.3 % ± 3.9 | 94.7 % ± 2.5 | 0.0 | 21576 | — | 143 (5/5) | 22037 |
| `random_policy` | 32.7 % ± 5.1 | 32.7 % ± 5.1 | 32.7 % ± 5.1 | 32.7 % ± 5.1 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `binary_pulse`: -19.7 pp [-46.4, 7.1], 0/4/1
- `delays_only`: -5.0 pp [-27.9, 17.9], 1/4/0
- `first_spike_only`: -11.3 pp [-40.8, 18.1], 1/4/0
- `temporal_pulse`: -21.7 pp [-53.7, 10.4], 1/4/0
- `readout_reservoir`: +6.3 pp [-17.1, 29.8], 1/3/1
- `readout_plastic`: +5.7 pp [-19.5, 30.8], 1/3/1
- `baseline_noisytrain`: +0.0 pp [-27.8, 27.8], 1/4/0
- `binary_pulse_noisytrain`: +5.0 pp [-21.9, 31.9], 1/3/1
- `ann_counts`: +10.0 pp [-14.5, 34.5], 3/1/1
- `ann_raster`: +8.0 pp [-19.0, 35.0], 2/2/1

## and (logic)

Mejor política constante: 75.0 %.

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 73.7 % ± 16.3 | 66.5 % ± 13.4 | 70.6 % ± 16.3 | 74.6 % ± 18.0 | 172.6 | 6689 | 14.1 | 288 (5/5) | 4105 |
| `binary_pulse` | 76.3 % ± 23.1 | 68.4 % ± 24.2 | 75.8 % ± 23.5 | 75.9 % ± 25.2 | 150.8 | 5936 | 12.3 | 396 (5/5) | 4105 |
| `delays_only` | 74.5 % ± 12.6 | 63.0 % ± 19.8 | 69.3 % ± 18.1 | 76.0 % ± 14.9 | 139.7 | 5693 | 11.4 | 365 (5/5) | 4105 |
| `first_spike_only` | 64.7 % ± 6.9 | 60.1 % ± 7.2 | 64.8 % ± 6.1 | 65.3 % ± 6.9 | 124.4 | 5486 | 22.0 | 827 (3/5) | 4105 |
| `temporal_pulse` | 51.4 % ± 3.3 | 46.7 % ± 2.9 | 51.6 % ± 5.1 | 53.0 % ± 3.2 | 68.4 | 3749 | 19.3 | nunca | 4105 |
| `readout_reservoir` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 208.3 | 8003 | 8.9 | 91 (5/5) | 4105 |
| `readout_plastic` | 99.8 % ± 0.3 | 98.5 % ± 1.7 | 99.6 % ± 0.4 | 99.8 % ± 0.4 | 98.7 | 5074 | 22.6 | 67 (5/5) | 4105 |
| `baseline_noisytrain` | 78.5 % ± 21.2 | 75.4 % ± 18.0 | 78.5 % ± 20.8 | 78.0 % ± 20.4 | 202.2 | 7455 | 13.0 | 161 (5/5) | 4105 |
| `binary_pulse_noisytrain` | 83.9 % ± 22.1 | 80.7 % ± 22.5 | 83.0 % ± 22.6 | 81.1 % ± 22.6 | 205.0 | 7480 | 10.1 | 270 (5/5) | 4105 |
| `ann_counts` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 0.0 | 196 | — | 176 (5/5) | 267 |
| `ann_raster` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 0.0 | 31588 | — | 87 (5/5) | 32203 |
| `random_policy` | 51.9 % ± 2.3 | 51.9 % ± 2.3 | 51.9 % ± 2.3 | 51.9 % ± 2.3 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `binary_pulse`: +2.6 pp [-12.9, 18.1], 4/1/0
- `delays_only`: +0.8 pp [-11.4, 13.0], 2/3/0
- `first_spike_only`: -9.0 pp [-23.1, 5.1], 1/4/0
- `temporal_pulse`: -22.3 pp [-39.5, -5.1], 0/5/0
- `readout_reservoir`: +26.3 pp [6.1, 46.5], 5/0/0
- `readout_plastic`: +26.1 pp [5.8, 46.4], 5/0/0
- `baseline_noisytrain`: +4.8 pp [-9.4, 19.0], 3/2/0
- `binary_pulse_noisytrain`: +10.2 pp [-0.4, 20.8], 4/1/0
- `ann_counts`: +26.3 pp [6.1, 46.5], 5/0/0
- `ann_raster`: +26.3 pp [6.1, 46.5], 5/0/0

## or (logic)

Mejor política constante: 75.0 %.

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 76.4 % ± 16.0 | 73.2 % ± 13.5 | 74.7 % ± 12.9 | 76.8 % ± 14.7 | 194.9 | 7341 | 19.1 | 165 (5/5) | 4105 |
| `binary_pulse` | 77.8 % ± 16.1 | 70.2 % ± 20.5 | 77.0 % ± 16.2 | 78.6 % ± 16.4 | 157.2 | 6208 | 13.5 | 355 (5/5) | 4105 |
| `delays_only` | 73.9 % ± 8.5 | 64.7 % ± 8.5 | 69.9 % ± 6.3 | 75.9 % ± 7.7 | 146.3 | 5859 | 13.6 | 416 (5/5) | 4105 |
| `first_spike_only` | 61.3 % ± 11.3 | 55.9 % ± 10.9 | 57.8 % ± 12.4 | 59.2 % ± 11.5 | 128.9 | 5581 | 24.9 | 1154 (2/5) | 4105 |
| `temporal_pulse` | 50.0 % ± 2.0 | 49.0 % ± 9.0 | 54.4 % ± 5.3 | 53.0 % ± 5.2 | 67.9 | 3729 | 18.4 | nunca | 4105 |
| `readout_reservoir` | 100.0 % ± 0.0 | 99.9 % ± 0.2 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 210.8 | 8102 | 9.5 | 86 (5/5) | 4105 |
| `readout_plastic` | 99.9 % ± 0.2 | 98.6 % ± 1.6 | 99.6 % ± 0.5 | 99.5 % ± 0.9 | 106.5 | 5315 | 23.7 | 52 (5/5) | 4105 |
| `baseline_noisytrain` | 77.1 % ± 13.2 | 74.6 % ± 13.4 | 74.1 % ± 14.4 | 74.7 % ± 14.7 | 223.2 | 8091 | 16.7 | 200 (5/5) | 4105 |
| `binary_pulse_noisytrain` | 84.4 % ± 12.8 | 81.3 % ± 14.7 | 84.1 % ± 13.2 | 83.3 % ± 14.2 | 198.0 | 7282 | 12.3 | 323 (5/5) | 4105 |
| `ann_counts` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 0.0 | 196 | — | 157 (5/5) | 267 |
| `ann_raster` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 0.0 | 31588 | — | 81 (5/5) | 32203 |
| `random_policy` | 47.7 % ± 4.1 | 47.7 % ± 4.1 | 47.7 % ± 4.1 | 47.7 % ± 4.1 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `binary_pulse`: +1.4 pp [-7.2, 10.0], 3/2/0
- `delays_only`: -2.5 pp [-15.3, 10.3], 3/2/0
- `first_spike_only`: -15.1 pp [-27.0, -3.2], 0/5/0
- `temporal_pulse`: -26.4 pp [-46.6, -6.2], 0/5/0
- `readout_reservoir`: +23.6 pp [3.8, 43.4], 5/0/0
- `readout_plastic`: +23.5 pp [3.5, 43.5], 5/0/0
- `baseline_noisytrain`: +0.7 pp [-11.9, 13.3], 3/2/0
- `binary_pulse_noisytrain`: +8.0 pp [1.7, 14.3], 4/1/0
- `ann_counts`: +23.6 pp [3.8, 43.4], 5/0/0
- `ann_raster`: +23.6 pp [3.8, 43.4], 5/0/0

## nand (logic)

Mejor política constante: 75.0 %.

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 73.1 % ± 12.3 | 68.7 % ± 16.6 | 71.8 % ± 14.1 | 73.4 % ± 11.9 | 177.7 | 6846 | 17.4 | 152 (5/5) | 4105 |
| `binary_pulse` | 80.7 % ± 18.0 | 71.8 % ± 16.6 | 78.4 % ± 17.5 | 74.0 % ± 16.6 | 156.4 | 6108 | 12.3 | 269 (5/5) | 4105 |
| `delays_only` | 71.5 % ± 13.4 | 61.9 % ± 13.1 | 67.2 % ± 13.3 | 73.1 % ± 13.0 | 141.3 | 5720 | 13.1 | 264 (5/5) | 4105 |
| `first_spike_only` | 61.3 % ± 11.3 | 58.6 % ± 13.9 | 58.9 % ± 10.2 | 60.7 % ± 10.6 | 128.9 | 5575 | 23.7 | 1228 (4/5) | 4105 |
| `temporal_pulse` | 56.6 % ± 4.7 | 49.4 % ± 4.9 | 55.7 % ± 4.0 | 54.7 % ± 1.8 | 72.8 | 3853 | 19.0 | 752 (1/5) | 4105 |
| `readout_reservoir` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 209.8 | 8062 | 9.5 | 97 (5/5) | 4105 |
| `readout_plastic` | 100.0 % ± 0.0 | 99.4 % ± 0.5 | 99.8 % ± 0.3 | 100.0 % ± 0.0 | 98.3 | 5059 | 22.8 | 96 (5/5) | 4105 |
| `baseline_noisytrain` | 74.9 % ± 8.1 | 73.2 % ± 11.2 | 72.7 % ± 8.8 | 72.7 % ± 9.0 | 206.4 | 7554 | 14.8 | 156 (5/5) | 4105 |
| `binary_pulse_noisytrain` | 87.3 % ± 11.7 | 82.8 % ± 14.8 | 83.5 % ± 16.1 | 81.8 % ± 14.9 | 199.4 | 7242 | 9.5 | 218 (5/5) | 4105 |
| `ann_counts` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 0.0 | 196 | — | 162 (5/5) | 267 |
| `ann_raster` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 0.0 | 31588 | — | 102 (5/5) | 32203 |
| `random_policy` | 48.9 % ± 3.7 | 48.9 % ± 3.7 | 48.9 % ± 3.7 | 48.9 % ± 3.7 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `binary_pulse`: +7.6 pp [-9.3, 24.5], 4/1/0
- `delays_only`: -1.6 pp [-9.8, 6.6], 3/2/0
- `first_spike_only`: -11.8 pp [-25.0, 1.4], 1/4/0
- `temporal_pulse`: -16.5 pp [-29.8, -3.2], 0/5/0
- `readout_reservoir`: +26.9 pp [11.6, 42.2], 5/0/0
- `readout_plastic`: +26.9 pp [11.6, 42.2], 5/0/0
- `baseline_noisytrain`: +1.8 pp [-7.8, 11.4], 3/1/1
- `binary_pulse_noisytrain`: +14.2 pp [5.6, 22.8], 5/0/0
- `ann_counts`: +26.9 pp [11.6, 42.2], 5/0/0
- `ann_raster`: +26.9 pp [11.6, 42.2], 5/0/0

## not (logic)

Mejor política constante: 50.0 %.

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 98.6 % ± 1.2 | 94.9 % ± 1.7 | 97.5 % ± 2.3 | 99.2 % ± 0.9 | 144.3 | 4820 | 22.4 | 56 (5/5) | 4039 |
| `binary_pulse` | 98.0 % ± 1.8 | 87.9 % ± 5.8 | 98.8 % ± 1.2 | 98.3 % ± 1.7 | 100.7 | 3434 | 14.1 | 139 (5/5) | 4039 |
| `delays_only` | 98.4 % ± 2.0 | 95.3 % ± 1.8 | 97.3 % ± 1.5 | 99.5 % ± 0.9 | 113.3 | 3860 | 16.7 | 73 (5/5) | 4039 |
| `first_spike_only` | 89.5 % ± 7.3 | 85.7 % ± 6.2 | 89.8 % ± 5.6 | 91.1 % ± 2.6 | 103.7 | 3766 | 31.7 | 453 (5/5) | 4039 |
| `temporal_pulse` | 62.6 % ± 3.8 | 58.3 % ± 5.2 | 67.9 % ± 4.1 | 63.9 % ± 3.0 | 32.2 | 1686 | 20.4 | nunca | 4039 |
| `readout_reservoir` | 100.0 % ± 0.0 | 99.9 % ± 0.2 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 129.9 | 4722 | 12.8 | 99 (5/5) | 4039 |
| `readout_plastic` | 100.0 % ± 0.0 | 99.2 % ± 0.3 | 99.8 % ± 0.3 | 100.0 % ± 0.0 | 89.8 | 3730 | 32.3 | 58 (5/5) | 4039 |
| `baseline_noisytrain` | 100.0 % ± 0.0 | 98.1 % ± 1.1 | 99.6 % ± 0.9 | 99.9 % ± 0.2 | 191.7 | 6100 | 19.5 | 53 (5/5) | 4039 |
| `binary_pulse_noisytrain` | 99.9 % ± 0.2 | 98.5 % ± 0.7 | 99.9 % ± 0.2 | 99.8 % ± 0.3 | 157.4 | 4987 | 12.6 | 93 (5/5) | 4039 |
| `ann_counts` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 0.0 | 130 | — | 112 (5/5) | 199 |
| `ann_raster` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 0.0 | 15858 | — | 73 (5/5) | 16231 |
| `random_policy` | 48.5 % ± 4.8 | 48.5 % ± 4.8 | 48.5 % ± 4.8 | 48.5 % ± 4.8 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `binary_pulse`: -0.6 pp [-3.2, 2.0], 2/3/0
- `delays_only`: -0.2 pp [-1.4, 1.0], 3/2/0
- `first_spike_only`: -9.1 pp [-17.8, -0.4], 0/5/0
- `temporal_pulse`: -36.0 pp [-42.1, -29.9], 0/5/0
- `readout_reservoir`: +1.4 pp [-0.1, 2.9], 5/0/0
- `readout_plastic`: +1.4 pp [-0.1, 2.9], 5/0/0
- `baseline_noisytrain`: +1.4 pp [-0.1, 2.9], 5/0/0
- `binary_pulse_noisytrain`: +1.3 pp [0.1, 2.5], 5/0/0
- `ann_counts`: +1.4 pp [-0.1, 2.9], 5/0/0
- `ann_raster`: +1.4 pp [-0.1, 2.9], 5/0/0

## xor (logic)

Mejor política constante: 50.0 %.

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 82.9 % ± 10.4 | 80.9 % ± 8.5 | 84.5 % ± 7.6 | 79.5 % ± 11.7 | 148.1 | 6001 | 16.0 | 452 (5/5) | 4105 |
| `binary_pulse` | 88.5 % ± 3.9 | 85.8 % ± 4.0 | 85.7 % ± 4.1 | 79.8 % ± 10.1 | 150.4 | 5974 | 13.3 | 334 (5/5) | 4105 |
| `delays_only` | 72.9 % ± 7.9 | 70.3 % ± 6.7 | 75.6 % ± 4.9 | 68.9 % ± 5.8 | 105.4 | 4720 | 11.6 | 788 (4/5) | 4105 |
| `first_spike_only` | 59.8 % ± 2.4 | 59.5 % ± 5.5 | 63.8 % ± 3.8 | 56.8 % ± 3.3 | 96.2 | 4646 | 22.6 | nunca | 4105 |
| `temporal_pulse` | 53.9 % ± 2.8 | 56.4 % ± 3.2 | 51.7 % ± 3.8 | 54.9 % ± 2.8 | 65.4 | 3648 | 19.3 | nunca | 4105 |
| `readout_reservoir` | 99.9 % ± 0.2 | 99.9 % ± 0.2 | 100.0 % ± 0.0 | 99.8 % ± 0.3 | 211.2 | 8101 | 9.3 | 369 (5/5) | 4105 |
| `readout_plastic` | 98.9 % ± 1.5 | 98.0 % ± 1.8 | 99.6 % ± 0.4 | 97.7 % ± 3.9 | 88.6 | 4785 | 22.9 | 136 (5/5) | 4105 |
| `baseline_noisytrain` | 82.4 % ± 3.2 | 81.7 % ± 6.1 | 83.0 % ± 5.5 | 76.7 % ± 6.5 | 176.0 | 6696 | 15.8 | 537 (5/5) | 4105 |
| `binary_pulse_noisytrain` | 89.0 % ± 6.7 | 88.6 % ± 3.8 | 85.3 % ± 9.6 | 80.6 % ± 10.7 | 195.8 | 7204 | 10.6 | 365 (5/5) | 4105 |
| `ann_counts` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 0.0 | 196 | — | 297 (5/5) | 267 |
| `ann_raster` | 99.6 % ± 0.9 | 98.8 % ± 2.7 | 98.7 % ± 2.9 | 99.5 % ± 1.1 | 0.0 | 31588 | — | 181 (5/5) | 32203 |
| `random_policy` | 47.8 % ± 4.2 | 47.8 % ± 4.2 | 47.8 % ± 4.2 | 47.8 % ± 4.2 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `binary_pulse`: +5.6 pp [-4.8, 16.0], 3/1/1
- `delays_only`: -10.0 pp [-23.6, 3.6], 1/4/0
- `first_spike_only`: -23.1 pp [-36.4, -9.8], 0/5/0
- `temporal_pulse`: -29.0 pp [-41.3, -16.7], 0/5/0
- `readout_reservoir`: +17.0 pp [4.3, 29.7], 5/0/0
- `readout_plastic`: +16.0 pp [3.0, 29.0], 5/0/0
- `baseline_noisytrain`: -0.5 pp [-16.5, 15.5], 2/3/0
- `binary_pulse_noisytrain`: +6.1 pp [-4.3, 16.5], 4/1/0
- `ann_counts`: +17.1 pp [4.1, 30.1], 5/0/0
- `ann_raster`: +16.7 pp [3.9, 29.5], 5/0/0

## xor_and (logic)

Mejor política constante: 75.0 %.

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 62.2 % ± 10.2 | 51.5 % ± 8.0 | 56.9 % ± 8.8 | 66.5 % ± 6.7 | 169.9 | 7652 | 12.7 | 674 (5/5) | 4163 |
| `binary_pulse` | 64.6 % ± 11.1 | 54.9 % ± 11.5 | 63.1 % ± 12.9 | 70.1 % ± 12.7 | 181.1 | 7943 | 10.8 | 732 (5/5) | 4163 |
| `delays_only` | 61.7 % ± 8.7 | 45.2 % ± 6.1 | 53.6 % ± 6.4 | 65.1 % ± 6.7 | 156.5 | 7247 | 12.0 | 790 (4/5) | 4163 |
| `first_spike_only` | 50.6 % ± 8.4 | 46.0 % ± 8.7 | 47.8 % ± 7.5 | 52.6 % ± 8.6 | 126.4 | 6530 | 23.2 | nunca | 4163 |
| `temporal_pulse` | 50.6 % ± 7.9 | 48.4 % ± 6.0 | 51.8 % ± 5.7 | 53.6 % ± 7.4 | 91.8 | 5450 | 19.4 | nunca | 4163 |
| `readout_reservoir` | 77.4 % ± 6.3 | 78.0 % ± 7.6 | 77.8 % ± 7.2 | 76.7 % ± 4.7 | 282.1 | 11147 | 6.5 | 79 (5/5) | 4163 |
| `readout_plastic` | 96.4 % ± 4.9 | 95.5 % ± 4.8 | 96.8 % ± 5.3 | 93.8 % ± 5.5 | 117.1 | 6637 | 25.9 | 77 (5/5) | 4163 |
| `baseline_noisytrain` | 64.8 % ± 10.7 | 61.8 % ± 14.5 | 65.7 % ± 10.3 | 66.7 % ± 6.7 | 211.3 | 8833 | 11.5 | 660 (3/5) | 4163 |
| `binary_pulse_noisytrain` | 73.0 % ± 12.4 | 63.4 % ± 14.3 | 70.4 % ± 13.0 | 76.6 % ± 9.3 | 218.3 | 8970 | 10.2 | 535 (3/5) | 4163 |
| `ann_counts` | 99.9 % ± 0.2 | 99.8 % ± 0.4 | 100.0 % ± 0.0 | 99.9 % ± 0.2 | 0.0 | 262 | — | 258 (5/5) | 335 |
| `ann_raster` | 98.7 % ± 2.2 | 98.5 % ± 1.8 | 99.0 % ± 2.0 | 98.4 % ± 2.3 | 0.0 | 47318 | — | 129 (5/5) | 48175 |
| `random_policy` | 48.7 % ± 3.1 | 48.7 % ± 3.1 | 48.7 % ± 3.1 | 48.7 % ± 3.1 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `binary_pulse`: +2.4 pp [-7.3, 12.1], 2/3/0
- `delays_only`: -0.5 pp [-6.2, 5.2], 3/2/0
- `first_spike_only`: -11.6 pp [-16.3, -6.9], 0/5/0
- `temporal_pulse`: -11.6 pp [-16.0, -7.2], 0/5/0
- `readout_reservoir`: +15.2 pp [3.2, 27.2], 5/0/0
- `readout_plastic`: +34.2 pp [26.7, 41.7], 5/0/0
- `baseline_noisytrain`: +2.6 pp [-11.3, 16.5], 4/1/0
- `binary_pulse_noisytrain`: +10.8 pp [-5.9, 27.5], 4/1/0
- `ann_counts`: +37.7 pp [25.1, 50.3], 5/0/0
- `ann_raster`: +36.5 pp [26.2, 46.8], 5/0/0

## temporal_order (temporal)

Mejor política constante: 50.0 %.

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 81.1 % ± 6.4 | 68.0 % ± 2.4 | 52.6 % ± 2.3 | 54.4 % ± 3.3 | 207.8 | 9023 | 19.0 | 392 (5/5) | 4240 |
| `binary_pulse` | 85.8 % ± 8.8 | 66.4 % ± 3.7 | 49.9 % ± 2.7 | 57.0 % ± 5.0 | 209.4 | 9060 | 18.8 | 357 (5/5) | 4240 |
| `delays_only` | 85.5 % ± 9.5 | 70.1 % ± 6.5 | 62.1 % ± 3.8 | 71.3 % ± 7.9 | 172.0 | 8017 | 9.9 | 410 (5/5) | 4240 |
| `first_spike_only` | 59.2 % ± 6.5 | 48.9 % ± 3.0 | 44.9 % ± 1.7 | 45.2 % ± 5.4 | 113.1 | 6510 | 29.2 | 1389 (2/5) | 4240 |
| `temporal_pulse` | 58.5 % ± 5.3 | 56.5 % ± 3.5 | 56.7 % ± 2.5 | 52.1 % ± 3.6 | 103.7 | 6163 | 16.7 | 1212 (1/5) | 4240 |
| `readout_reservoir` | 74.1 % ± 20.9 | 56.4 % ± 5.7 | 52.8 % ± 3.2 | 55.6 % ± 9.8 | 284.1 | 11443 | 6.7 | 896 (3/5) | 4240 |
| `readout_plastic` | 90.9 % ± 3.9 | 67.5 % ± 7.0 | 53.4 % ± 4.1 | 56.2 % ± 5.7 | 113.9 | 6857 | 27.3 | 468 (5/5) | 4240 |
| `baseline_noisytrain` | 62.3 % ± 10.0 | 61.2 % ± 2.7 | 53.8 % ± 4.9 | 50.8 % ± 5.3 | 361.2 | 12792 | 12.7 | 188 (1/5) | 4240 |
| `binary_pulse_noisytrain` | 67.7 % ± 11.1 | 60.1 % ± 2.2 | 54.5 % ± 7.2 | 51.8 % ± 5.9 | 363.3 | 12852 | 12.0 | 988 (1/5) | 4240 |
| `ann_counts` | 51.7 % ± 3.6 | 52.5 % ± 4.4 | 51.7 % ± 3.6 | 51.6 % ± 1.8 | 0.0 | 328 | — | nunca | 403 |
| `ann_raster` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 80.3 % ± 5.2 | 100.0 % ± 0.0 | 0.0 | 63048 | — | 78 (5/5) | 64147 |
| `random_policy` | 49.1 % ± 3.0 | 49.1 % ± 3.0 | 49.1 % ± 3.0 | 49.1 % ± 3.0 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `binary_pulse`: +4.7 pp [-6.1, 15.5], 4/1/0
- `delays_only`: +4.4 pp [-4.9, 13.7], 4/1/0
- `first_spike_only`: -21.9 pp [-36.1, -7.7], 0/5/0
- `temporal_pulse`: -22.6 pp [-33.8, -11.4], 0/5/0
- `readout_reservoir`: -7.0 pp [-34.7, 20.7], 2/3/0
- `readout_plastic`: +9.8 pp [0.3, 19.3], 5/0/0
- `baseline_noisytrain`: -18.8 pp [-35.9, -1.7], 0/5/0
- `binary_pulse_noisytrain`: -13.4 pp [-34.2, 7.4], 0/5/0
- `ann_counts`: -29.4 pp [-39.4, -19.4], 0/5/0
- `ann_raster`: +18.9 pp [11.0, 26.8], 5/0/0

## temporal_interval (temporal)

Mejor política constante: 50.0 %.

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 65.8 % ± 6.1 | 54.4 % ± 1.2 | 55.7 % ± 2.2 | 69.2 % ± 7.9 | 312.1 | 15522 | 11.1 | 444 (5/5) | 4240 |
| `binary_pulse` | 71.0 % ± 6.0 | 53.8 % ± 3.4 | 53.8 % ± 4.2 | 69.5 % ± 6.4 | 333.4 | 16136 | 12.1 | 891 (4/5) | 4240 |
| `delays_only` | 72.5 % ± 4.0 | 55.4 % ± 2.8 | 53.2 % ± 5.0 | 68.3 % ± 4.3 | 279.8 | 14684 | 10.1 | 809 (5/5) | 4240 |
| `first_spike_only` | 60.4 % ± 3.0 | 54.8 % ± 4.1 | 56.4 % ± 4.4 | 57.1 % ± 2.9 | 295.0 | 15270 | 18.9 | nunca | 4240 |
| `temporal_pulse` | 61.1 % ± 2.8 | 54.8 % ± 1.8 | 53.7 % ± 5.2 | 57.6 % ± 4.7 | 230.0 | 13406 | 19.8 | 1171 (2/5) | 4240 |
| `readout_reservoir` | 52.6 % ± 1.8 | 52.6 % ± 1.8 | 52.6 % ± 1.8 | 52.6 % ± 1.8 | 1147.4 | 36464 | 4.4 | nunca | 4240 |
| `readout_plastic` | 68.6 % ± 25.8 | 53.0 % ± 4.9 | 55.6 % ± 8.2 | 59.7 % ± 13.7 | 269.3 | 14779 | 21.8 | 500 (3/5) | 4240 |
| `baseline_noisytrain` | 57.4 % ± 4.0 | 69.0 % ± 4.4 | 62.7 % ± 4.6 | 51.6 % ± 3.0 | 498.4 | 20461 | 8.2 | 1047 (4/5) | 4240 |
| `binary_pulse_noisytrain` | 56.3 % ± 7.0 | 64.0 % ± 4.0 | 59.5 % ± 5.9 | 52.2 % ± 4.0 | 522.9 | 21023 | 8.0 | 1213 (3/5) | 4240 |
| `ann_counts` | 50.0 % ± 3.4 | 51.4 % ± 1.1 | 51.2 % ± 3.8 | 47.1 % ± 4.2 | 0.0 | 328 | — | nunca | 403 |
| `ann_raster` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 90.8 % ± 4.7 | 100.0 % ± 0.0 | 0.0 | 63048 | — | 59 (5/5) | 64147 |
| `random_policy` | 51.6 % ± 1.4 | 51.6 % ± 1.4 | 51.6 % ± 1.4 | 51.6 % ± 1.4 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `binary_pulse`: +5.2 pp [-2.9, 13.3], 4/1/0
- `delays_only`: +6.7 pp [-2.1, 15.5], 4/0/1
- `first_spike_only`: -5.4 pp [-16.2, 5.4], 2/3/0
- `temporal_pulse`: -4.7 pp [-13.9, 4.5], 2/3/0
- `readout_reservoir`: -13.2 pp [-20.5, -5.9], 0/5/0
- `readout_plastic`: +2.8 pp [-30.1, 35.7], 2/3/0
- `baseline_noisytrain`: -8.4 pp [-16.9, 0.1], 1/4/0
- `binary_pulse_noisytrain`: -9.5 pp [-15.7, -3.3], 0/5/0
- `ann_counts`: -15.8 pp [-21.3, -10.3], 0/5/0
- `ann_raster`: +34.2 pp [26.6, 41.8], 5/0/0

## Lectura

- Un intervalo de confianza que cruza 0 significa que con estas semillas no hay diferencia demostrada.
- En las tareas temporales todas las arquitecturas de pulsos reciben el mismo patrón ya formado; el codificador no interviene y la diferencia proviene de la red (retardos) y del decodificador.
- Las observaciones de SkillWorld son binarias: ahí los codificadores binario y de latencia producen el mismo tren de pulsos.
- `no_output_fraction` alto indica decisiones tomadas al azar por falta de pulsos de salida.

Tiempo total: 2554.4 s (ver timing.csv).
