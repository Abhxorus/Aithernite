# DRHEN Neural Architecture Lab — resumen

Réplicas: 5 (semillas 1–5). Episodios de entrenamiento: 300 (skill) / 1500 (lógicas y temporales). Evaluación congelada: 60 / 200 episodios por condición. Ventana de decisión: 40 ticks (skill) / 120 ticks (lógicas y temporales).

Valores: media ± desviación estándar entre semillas. Los pulsos, las operaciones y la latencia se miden en la evaluación limpia, en tiempo simulado. Operaciones = eventos sinápticos (sumas) en los cerebros de pulsos y multiplicaciones-acumulación (MAC) en los controles sin pulsos.

## Arquitecturas

| Nombre | Mecanismos |
|---|---|
| `baseline` | Frecuencia (Bernoulli) + conteo de spikes, retardo 1: cerebro DRHEN actual |
| `stab_all` | readout_binned_delays + entropía + tasa de lectura y plasticidad de red decrecientes |
| `eprop_symmetric` | stab_all con la red aprendiendo por e-prop (señal por neurona con los pesos de la lectura) |
| `eprop_random` | stab_all con la red aprendiendo por e-prop (retroalimentación aleatoria fija) |
| `random_policy` | Acción uniforme al azar (referencia) |

## navigate (skill)

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 56.5 | 1975 | 7.8 | 50 (5/5) | 4651 |
| `stab_all` | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 33.8 | 4304 | 8.8 | 226 (5/5) | 4651 |
| `eprop_symmetric` | 100.0 % ± 0.0 | 96.3 % ± 8.2 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 35.9 | 4352 | 11.0 | 149 (5/5) | 4651 |
| `eprop_random` | 100.0 % ± 0.0 | 95.0 % ± 11.2 | 98.7 % ± 3.0 | 98.0 % ± 4.5 | 30.8 | 4201 | 8.8 | 228 (4/5) | 4651 |
| `random_policy` | 35.7 % ± 4.0 | 35.7 % ± 4.0 | 35.7 % ± 4.0 | 35.7 % ± 4.0 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `stab_all`: +0.0 pp [0.0, 0.0], 0/0/5
- `eprop_symmetric`: +0.0 pp [0.0, 0.0], 0/0/5
- `eprop_random`: +0.0 pp [0.0, 0.0], 0/0/5

## avoid (skill)

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 90.3 % ± 2.2 | 90.0 % ± 4.2 | 89.3 % ± 3.8 | 90.3 % ± 1.8 | 67.1 | 2996 | 6.8 | 86 (5/5) | 4651 |
| `stab_all` | 81.7 % ± 15.3 | 70.0 % ± 23.3 | 77.0 % ± 22.3 | 79.0 % ± 20.0 | 34.8 | 4960 | 9.6 | nunca | 4651 |
| `eprop_symmetric` | 89.7 % ± 4.6 | 85.0 % ± 6.2 | 88.0 % ± 7.2 | 90.0 % ± 5.4 | 37.4 | 5074 | 11.2 | 252 (2/5) | 4651 |
| `eprop_random` | 80.3 % ± 8.9 | 72.7 % ± 13.2 | 79.7 % ± 11.0 | 77.0 % ± 11.1 | 36.4 | 5014 | 9.1 | nunca | 4651 |
| `random_policy` | 28.3 % ± 7.8 | 28.3 % ± 7.8 | 28.3 % ± 7.8 | 28.3 % ± 7.8 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `stab_all`: -8.7 pp [-26.0, 8.7], 1/4/0
- `eprop_symmetric`: -0.7 pp [-8.8, 7.4], 3/2/0
- `eprop_random`: -10.0 pp [-20.3, 0.3], 0/5/0

## collect_return (skill)

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 86.7 % ± 2.4 | 78.0 % ± 8.3 | 85.0 % ± 2.4 | 85.3 % ± 1.8 | 65.1 | 2949 | 6.9 | 80 (5/5) | 4651 |
| `stab_all` | 89.3 % ± 2.8 | 85.3 % ± 2.7 | 86.3 % ± 2.7 | 88.3 % ± 4.7 | 37.6 | 5104 | 9.3 | nunca | 4651 |
| `eprop_symmetric` | 88.7 % ± 1.4 | 85.3 % ± 1.8 | 86.7 % ± 1.7 | 88.3 % ± 1.2 | 41.5 | 5207 | 10.4 | nunca | 4651 |
| `eprop_random` | 86.3 % ± 3.0 | 77.7 % ± 6.6 | 85.0 % ± 4.2 | 86.7 % ± 3.1 | 38.7 | 5120 | 8.8 | nunca | 4651 |
| `random_policy` | 10.3 % ± 3.4 | 10.3 % ± 3.4 | 10.3 % ± 3.4 | 10.3 % ± 3.4 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `stab_all`: +2.7 pp [-2.5, 7.9], 4/1/0
- `eprop_symmetric`: +2.0 pp [-2.5, 6.5], 2/1/2
- `eprop_random`: -0.3 pp [-4.8, 4.2], 1/2/2

## moving_hazard (skill)

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 85.7 % ± 20.0 | 80.0 % ± 20.8 | 79.3 % ± 22.3 | 82.7 % ± 23.9 | 74.6 | 3235 | 6.3 | 84 (5/5) | 4651 |
| `stab_all` | 86.7 % ± 6.2 | 77.7 % ± 15.9 | 81.7 % ± 9.9 | 92.0 % ± 5.6 | 35.3 | 5013 | 9.4 | nunca | 4651 |
| `eprop_symmetric` | 90.3 % ± 5.3 | 80.3 % ± 17.5 | 90.3 % ± 2.7 | 89.7 % ± 4.8 | 42.0 | 5187 | 10.6 | 248 (2/5) | 4651 |
| `eprop_random` | 88.7 % ± 15.2 | 77.7 % ± 28.7 | 83.3 % ± 25.3 | 84.0 % ± 17.6 | 34.3 | 5007 | 9.7 | nunca | 4651 |
| `random_policy` | 32.7 % ± 5.1 | 32.7 % ± 5.1 | 32.7 % ± 5.1 | 32.7 % ± 5.1 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `stab_all`: +1.0 pp [-30.8, 32.8], 1/4/0
- `eprop_symmetric`: +4.7 pp [-15.8, 25.1], 2/2/1
- `eprop_random`: +3.0 pp [-30.8, 36.8], 3/2/0

## and (logic)

Mejor política constante: 75.0 %.

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 73.7 % ± 16.3 | 66.5 % ± 13.4 | 70.6 % ± 16.3 | 74.6 % ± 18.0 | 172.6 | 6689 | 14.1 | 288 (5/5) | 4105 |
| `stab_all` | 99.3 % ± 1.0 | 97.4 % ± 2.6 | 99.0 % ± 1.2 | 99.3 % ± 0.8 | 85.5 | 5648 | 19.1 | 82 (5/5) | 4105 |
| `eprop_symmetric` | 98.0 % ± 3.3 | 95.0 % ± 3.1 | 97.4 % ± 4.1 | 98.4 % ± 3.0 | 89.7 | 5784 | 21.3 | 83 (5/5) | 4105 |
| `eprop_random` | 98.4 % ± 1.6 | 96.1 % ± 2.8 | 97.9 % ± 2.9 | 98.9 % ± 1.1 | 87.2 | 5709 | 19.8 | 85 (5/5) | 4105 |
| `random_policy` | 51.9 % ± 2.3 | 51.9 % ± 2.3 | 51.9 % ± 2.3 | 51.9 % ± 2.3 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `stab_all`: +25.6 pp [6.2, 45.0], 5/0/0
- `eprop_symmetric`: +24.3 pp [8.0, 40.6], 5/0/0
- `eprop_random`: +24.7 pp [5.7, 43.7], 5/0/0

## or (logic)

Mejor política constante: 75.0 %.

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 76.4 % ± 16.0 | 73.2 % ± 13.5 | 74.7 % ± 12.9 | 76.8 % ± 14.7 | 194.9 | 7341 | 19.1 | 165 (5/5) | 4105 |
| `stab_all` | 99.9 % ± 0.2 | 97.8 % ± 1.2 | 99.4 % ± 0.8 | 99.8 % ± 0.4 | 85.4 | 5663 | 20.3 | 53 (5/5) | 4105 |
| `eprop_symmetric` | 100.0 % ± 0.0 | 96.9 % ± 1.7 | 99.3 % ± 0.8 | 100.0 % ± 0.0 | 90.7 | 5844 | 20.6 | 55 (5/5) | 4105 |
| `eprop_random` | 100.0 % ± 0.0 | 97.9 % ± 2.0 | 99.6 % ± 0.9 | 99.9 % ± 0.2 | 89.9 | 5805 | 18.8 | 54 (5/5) | 4105 |
| `random_policy` | 47.7 % ± 4.1 | 47.7 % ± 4.1 | 47.7 % ± 4.1 | 47.7 % ± 4.1 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `stab_all`: +23.5 pp [3.8, 43.2], 5/0/0
- `eprop_symmetric`: +23.6 pp [3.8, 43.4], 5/0/0
- `eprop_random`: +23.6 pp [3.8, 43.4], 5/0/0

## nand (logic)

Mejor política constante: 75.0 %.

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 73.1 % ± 12.3 | 68.7 % ± 16.6 | 71.8 % ± 14.1 | 73.4 % ± 11.9 | 177.7 | 6846 | 17.4 | 152 (5/5) | 4105 |
| `stab_all` | 100.0 % ± 0.0 | 97.6 % ± 1.3 | 99.1 % ± 1.0 | 100.0 % ± 0.0 | 84.2 | 5593 | 19.1 | 64 (5/5) | 4105 |
| `eprop_symmetric` | 98.4 % ± 2.5 | 94.6 % ± 2.8 | 98.2 % ± 1.7 | 98.4 % ± 2.6 | 89.6 | 5796 | 20.7 | 62 (5/5) | 4105 |
| `eprop_random` | 99.5 % ± 0.5 | 97.3 % ± 0.7 | 98.8 % ± 0.4 | 99.1 % ± 1.0 | 88.5 | 5764 | 18.9 | 65 (5/5) | 4105 |
| `random_policy` | 48.9 % ± 3.7 | 48.9 % ± 3.7 | 48.9 % ± 3.7 | 48.9 % ± 3.7 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `stab_all`: +26.9 pp [11.6, 42.2], 5/0/0
- `eprop_symmetric`: +25.3 pp [11.3, 39.3], 5/0/0
- `eprop_random`: +26.4 pp [11.6, 41.2], 5/0/0

## not (logic)

Mejor política constante: 50.0 %.

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 98.6 % ± 1.2 | 94.9 % ± 1.7 | 97.5 % ± 2.3 | 99.2 % ± 0.9 | 144.3 | 4820 | 22.4 | 56 (5/5) | 4039 |
| `stab_all` | 99.7 % ± 0.4 | 97.8 % ± 0.6 | 99.1 % ± 0.4 | 100.0 % ± 0.0 | 61.6 | 3898 | 24.6 | 63 (5/5) | 4039 |
| `eprop_symmetric` | 93.5 % ± 5.8 | 78.5 % ± 7.6 | 85.1 % ± 8.0 | 95.5 % ± 3.7 | 60.8 | 3935 | 25.1 | 58 (5/5) | 4039 |
| `eprop_random` | 94.2 % ± 5.7 | 79.0 % ± 8.0 | 86.0 % ± 8.8 | 96.6 % ± 4.0 | 56.0 | 3788 | 23.5 | 61 (5/5) | 4039 |
| `random_policy` | 48.5 % ± 4.8 | 48.5 % ± 4.8 | 48.5 % ± 4.8 | 48.5 % ± 4.8 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `stab_all`: +1.1 pp [-0.7, 2.9], 4/1/0
- `eprop_symmetric`: -5.1 pp [-11.1, 0.9], 0/5/0
- `eprop_random`: -4.4 pp [-10.2, 1.4], 0/4/1

## xor (logic)

Mejor política constante: 50.0 %.

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 82.9 % ± 10.4 | 80.9 % ± 8.5 | 84.5 % ± 7.6 | 79.5 % ± 11.7 | 148.1 | 6001 | 16.0 | 452 (5/5) | 4105 |
| `stab_all` | 99.8 % ± 0.3 | 97.2 % ± 1.8 | 99.1 % ± 0.9 | 99.8 % ± 0.3 | 81.1 | 5552 | 19.9 | 149 (5/5) | 4105 |
| `eprop_symmetric` | 99.5 % ± 0.7 | 93.2 % ± 2.4 | 98.3 % ± 0.6 | 99.6 % ± 0.5 | 83.9 | 5628 | 19.3 | 131 (5/5) | 4105 |
| `eprop_random` | 99.2 % ± 0.7 | 93.6 % ± 2.0 | 98.1 % ± 0.2 | 99.2 % ± 0.8 | 85.2 | 5690 | 20.2 | 134 (5/5) | 4105 |
| `random_policy` | 47.8 % ± 4.2 | 47.8 % ± 4.2 | 47.8 % ± 4.2 | 47.8 % ± 4.2 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `stab_all`: +16.9 pp [3.9, 29.9], 5/0/0
- `eprop_symmetric`: +16.6 pp [3.6, 29.6], 5/0/0
- `eprop_random`: +16.3 pp [2.9, 29.7], 5/0/0

## xor_and (logic)

Mejor política constante: 75.0 %.

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 62.2 % ± 10.2 | 51.5 % ± 8.0 | 56.9 % ± 8.8 | 66.5 % ± 6.7 | 169.9 | 7652 | 12.7 | 674 (5/5) | 4163 |
| `stab_all` | 96.2 % ± 4.6 | 95.1 % ± 4.8 | 96.3 % ± 4.9 | 95.0 % ± 5.1 | 100.5 | 7140 | 22.0 | 79 (5/5) | 4163 |
| `eprop_symmetric` | 91.9 % ± 5.8 | 89.6 % ± 5.3 | 91.7 % ± 5.9 | 92.1 % ± 5.7 | 90.2 | 6856 | 21.7 | 100 (5/5) | 4163 |
| `eprop_random` | 92.4 % ± 5.7 | 89.8 % ± 6.1 | 92.6 % ± 5.4 | 91.7 % ± 5.1 | 91.1 | 6881 | 20.6 | 102 (5/5) | 4163 |
| `random_policy` | 48.7 % ± 3.1 | 48.7 % ± 3.1 | 48.7 % ± 3.1 | 48.7 % ± 3.1 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `stab_all`: +34.0 pp [26.5, 41.5], 5/0/0
- `eprop_symmetric`: +29.7 pp [19.9, 39.5], 5/0/0
- `eprop_random`: +30.2 pp [19.8, 40.6], 5/0/0

## temporal_order (temporal)

Mejor política constante: 50.0 %.

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 81.1 % ± 6.4 | 68.0 % ± 2.4 | 52.6 % ± 2.3 | 54.4 % ± 3.3 | 207.8 | 9023 | 19.0 | 392 (5/5) | 4240 |
| `stab_all` | 97.5 % ± 2.6 | 88.3 % ± 2.3 | 80.5 % ± 11.9 | 78.9 % ± 13.0 | 103.5 | 7609 | 17.3 | 202 (5/5) | 4240 |
| `eprop_symmetric` | 93.4 % ± 5.2 | 79.0 % ± 7.5 | 73.5 % ± 9.5 | 77.1 % ± 11.7 | 100.3 | 7525 | 18.7 | 206 (5/5) | 4240 |
| `eprop_random` | 90.7 % ± 7.5 | 78.9 % ± 6.2 | 74.9 % ± 9.8 | 80.7 % ± 9.8 | 103.4 | 7609 | 18.9 | 187 (5/5) | 4240 |
| `random_policy` | 49.1 % ± 3.0 | 49.1 % ± 3.0 | 49.1 % ± 3.0 | 49.1 % ± 3.0 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `stab_all`: +16.4 pp [6.3, 26.5], 5/0/0
- `eprop_symmetric`: +12.3 pp [2.4, 22.2], 5/0/0
- `eprop_random`: +9.6 pp [-7.3, 26.5], 3/2/0

## temporal_interval (temporal)

Mejor política constante: 50.0 %.

| Arquitectura | Eval limpia | drop20 | jitter2 | background2 | Spikes red/decisión | Operaciones/decisión | Latencia (ticks) | Episodios hasta 80 % | Sinapsis o parámetros |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 65.8 % ± 6.1 | 54.4 % ± 1.2 | 55.7 % ± 2.2 | 69.2 % ± 7.9 | 312.1 | 15522 | 11.1 | 444 (5/5) | 4240 |
| `stab_all` | 85.9 % ± 7.4 | 61.5 % ± 8.1 | 62.8 % ± 7.3 | 76.5 % ± 16.2 | 189.6 | 13498 | 17.0 | 359 (4/5) | 4240 |
| `eprop_symmetric` | 68.4 % ± 20.0 | 54.3 % ± 7.1 | 57.5 % ± 9.5 | 63.5 % ± 12.3 | 133.6 | 11938 | 20.0 | 426 (3/5) | 4240 |
| `eprop_random` | 82.6 % ± 17.5 | 56.5 % ± 7.1 | 58.2 % ± 6.6 | 60.1 % ± 9.1 | 134.3 | 11972 | 22.6 | 329 (3/5) | 4240 |
| `random_policy` | 51.6 % ± 1.4 | 51.6 % ± 1.4 | 51.6 % ± 1.4 | 51.6 % ± 1.4 | 0.0 | 0 | — | nunca | 0 |

Diferencia pareada en evaluación limpia frente a `baseline` (puntos porcentuales, IC 95 %, victorias/derrotas/empates por semilla):

- `stab_all`: +20.1 pp [9.0, 31.2], 5/0/0
- `eprop_symmetric`: +2.6 pp [-24.9, 30.1], 2/3/0
- `eprop_random`: +16.8 pp [-2.3, 35.9], 4/1/0

## Lectura

- Un intervalo de confianza que cruza 0 significa que con estas semillas no hay diferencia demostrada.
- En las tareas temporales todas las arquitecturas de pulsos reciben el mismo patrón ya formado; el codificador no interviene y la diferencia proviene de la red (retardos) y del decodificador.
- Las observaciones de SkillWorld son binarias: ahí los codificadores binario y de latencia producen el mismo tren de pulsos.
- `no_output_fraction` alto indica decisiones tomadas al azar por falta de pulsos de salida.

Tiempo total: 1601.9 s (ver timing.csv).
