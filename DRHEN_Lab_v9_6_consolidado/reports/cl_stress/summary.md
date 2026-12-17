# Prueba de estrés de la memoria con contraste (v8.4)

Semillas: 10 (cada una con su propio mundo). MLP y GRU de ≈ 27136 parámetros, lr 0,01 (calibrada en v8.3). Lote 16 + 16 de repetición. Umbral 90 %, evaluado cada 250 ejemplos.

Cada celda «red / sistema»: la red sola, y el sistema completo (la memoria responde las situaciones que conoce; la red, el resto). Azar = 6 %.

## S1. Cambios repetidos: A v0 → B → A v1 → A v0 (vuelve) → A v2

Ejemplos hasta 90 % en los colores que cambiaron (mediana; red / sistema):

| Red | Memoria | Cambio 1 (v1) | Vuelve la regla vieja (v0) | Cambio 2 (v2) | A final: vistas | A final: reservadas | B final | Memoria (ejemplos) |
|---|---|---|---|---|---|---|---|---|
| mlp | sin_memoria | 752 / 752 | 512 / 512 | 512 / 512 | 100 ± 0 / 100 ± 0 | 98 ± 3 / 98 ± 3 | 9 ± 6 / 9 ± 6 | 0 |
| mlp | repeticion | 1504 (2 de 10 no llegan en 3000) / nunca (10 de 10 no llegan en 3000) | 512 / 256 | 1760 (6 de 10 no llegan en 3000) / nunca (10 de 10 no llegan en 3000) | 95 ± 2 / 75 ± 0 | 88 ± 7 / 88 ± 7 | 96 ± 2 / 100 ± 0 | 1000 |
| mlp | contraste | 512 / 256 | 256 / 256 | 512 / 256 | 100 ± 0 / 100 ± 0 | 92 ± 6 / 92 ± 6 | 100 ± 0 / 100 ± 0 | 768 |
| mlp | confianza | 752 / 256 | 512 / 512 | 512 / 256 | 100 ± 0 / 100 ± 0 | 92 ± 8 / 92 ± 8 | 100 ± 1 / 100 ± 0 | 768 |
| mlp | versionada | 752 / 256 | 256 / 256 | 512 / 256 | 100 ± 0 / 100 ± 0 | 93 ± 7 / 93 ± 7 | 99 ± 1 / 100 ± 0 | 960 |
| gru | sin_memoria | 752 / 752 | 512 / 512 | 256 / 256 | 100 ± 0 / 100 ± 0 | 94 ± 8 / 94 ± 8 | 4 ± 5 / 4 ± 5 | 0 |
| gru | repeticion | 2512 (2 de 10 no llegan en 3000) / nunca (10 de 10 no llegan en 3000) | 256 / 256 | 1760 (6 de 10 no llegan en 3000) / nunca (10 de 10 no llegan en 3000) | 94 ± 4 / 75 ± 0 | 80 ± 10 / 80 ± 10 | 100 ± 0 / 100 ± 0 | 1000 |
| gru | contraste | 512 / 256 | 256 / 256 | 512 / 256 | 100 ± 0 / 100 ± 0 | 92 ± 10 / 92 ± 10 | 100 ± 0 / 100 ± 0 | 768 |
| gru | confianza | 512 / 256 | 256 / 512 | 512 / 256 | 100 ± 0 / 100 ± 0 | 92 ± 9 / 92 ± 9 | 100 ± 0 / 100 ± 0 | 768 |
| gru | versionada | 512 / 256 | 256 / 256 | 512 / 256 | 100 ± 0 / 100 ± 0 | 89 ± 12 / 89 ± 12 | 100 ± 0 / 100 ± 0 | 960 |

## S2. Ruido: 10 % de etiquetas de entrenamiento falsas (A → B → A v1)

| Red | Memoria | A tras B | Cambiadas en A v1 | A v1 sin cambio | A v1 reservadas | B final | Cambios de memoria (falsos / total) |
|---|---|---|---|---|---|---|---|
| mlp | sin_memoria | 6 ± 6 / 6 ± 6 | 100 ± 1 / 100 ± 1 | 100 ± 0 / 100 ± 0 | 91 ± 11 / 91 ± 11 | 5 ± 4 / 5 ± 4 | 0 / 0 |
| mlp | repeticion | 90 ± 3 / 100 ± 0 | 87 ± 6 / 16 ± 8 | 95 ± 2 / 79 ± 2 | 81 ± 11 / 81 ± 11 | 91 ± 3 / 100 ± 0 | 0 / 0 |
| mlp | contraste | 83 ± 6 / 89 ± 7 | 99 ± 1 / 87 ± 8 | 99 ± 1 / 86 ± 3 | 86 ± 13 / 86 ± 13 | 90 ± 5 / 90 ± 3 | 1389 / 2661 |
| mlp | confianza | 98 ± 2 / 100 ± 0 | 100 ± 0 / 100 ± 0 | 99 ± 1 / 100 ± 0 | 85 ± 12 / 85 ± 12 | 97 ± 1 / 100 ± 0 | 0 / 21 |
| mlp | versionada | 98 ± 1 / 100 ± 0 | 100 ± 0 / 100 ± 0 | 100 ± 1 / 100 ± 0 | 89 ± 12 / 89 ± 12 | 99 ± 1 / 100 ± 0 | 0 / 22 |
| gru | sin_memoria | 6 ± 6 / 6 ± 6 | 100 ± 0 / 100 ± 0 | 100 ± 0 / 100 ± 0 | 87 ± 16 / 87 ± 16 | 5 ± 4 / 5 ± 4 | 0 / 0 |
| gru | repeticion | 95 ± 2 / 100 ± 0 | 89 ± 6 / 16 ± 8 | 97 ± 1 / 79 ± 2 | 82 ± 13 / 82 ± 13 | 97 ± 2 / 100 ± 0 | 0 / 0 |
| gru | contraste | 92 ± 7 / 89 ± 7 | 100 ± 1 / 87 ± 8 | 99 ± 1 / 86 ± 3 | 88 ± 9 / 88 ± 9 | 94 ± 3 / 90 ± 3 | 1389 / 2661 |
| gru | confianza | 100 ± 0 / 100 ± 0 | 100 ± 0 / 100 ± 0 | 100 ± 1 / 100 ± 0 | 90 ± 10 / 90 ± 10 | 100 ± 0 / 100 ± 0 | 0 / 21 |
| gru | versionada | 100 ± 0 / 100 ± 0 | 100 ± 1 / 100 ± 0 | 100 ± 0 / 100 ± 0 | 92 ± 11 / 92 ± 11 | 100 ± 0 / 100 ± 0 | 0 / 22 |

«A v1 sin cambio» es el acierto en todas las vistas de A v1 (incluye las cambiadas). Un cambio de memoria es falso si la nueva etiqueta no es la verdadera. Con 2 colores cambiados hay 12 situaciones vistas que deben cambiar.

## S3. Contexto: castillo y cueva empiezan con la misma regla; luego cambia solo el castillo

| Red | Memoria | Castillo: cambiadas (deben ser nuevas) | Cueva: mismos colores (deben seguir viejas) | Cueva completa | Castillo reservadas | Ejemplos hasta 90 % |
|---|---|---|---|---|---|---|
| mlp | sin_memoria | 100 ± 0 / 100 ± 0 | 1 ± 4 / 1 ± 4 | 75 ± 0 / 75 ± 0 | 97 ± 8 / 97 ± 8 | 512 / 512 |
| mlp | repeticion | 82 ± 9 / 15 ± 9 | 99 ± 2 / 100 ± 0 | 100 ± 1 / 100 ± 0 | 93 ± 4 / 93 ± 4 | 2512 (3 de 10 no llegan en 3000) / nunca (10 de 10 no llegan en 3000) |
| mlp | contraste | 100 ± 0 / 100 ± 0 | 100 ± 0 / 100 ± 0 | 100 ± 0 / 100 ± 0 | 99 ± 2 / 99 ± 2 | 512 / 256 |
| mlp | confianza | 100 ± 0 / 100 ± 0 | 100 ± 1 / 100 ± 0 | 100 ± 0 / 100 ± 0 | 98 ± 5 / 98 ± 5 | 752 / 256 |
| mlp | versionada | 100 ± 0 / 100 ± 0 | 100 ± 0 / 100 ± 0 | 100 ± 0 / 100 ± 0 | 98 ± 5 / 98 ± 5 | 752 / 256 |
| gru | sin_memoria | 100 ± 0 / 100 ± 0 | 1 ± 3 / 1 ± 3 | 74 ± 1 / 74 ± 1 | 97 ± 8 / 97 ± 8 | 752 / 752 |
| gru | repeticion | 85 ± 11 / 15 ± 9 | 100 ± 0 / 100 ± 0 | 100 ± 0 / 100 ± 0 | 90 ± 5 / 90 ± 5 | 2000 (2 de 10 no llegan en 3000) / nunca (10 de 10 no llegan en 3000) |
| gru | contraste | 100 ± 0 / 100 ± 0 | 100 ± 0 / 100 ± 0 | 100 ± 0 / 100 ± 0 | 99 ± 3 / 99 ± 3 | 752 / 256 |
| gru | confianza | 100 ± 0 / 100 ± 0 | 100 ± 0 / 100 ± 0 | 100 ± 0 / 100 ± 0 | 99 ± 4 / 99 ± 4 | 512 / 256 |
| gru | versionada | 100 ± 0 / 100 ± 0 | 100 ± 0 / 100 ± 0 | 100 ± 0 / 100 ± 0 | 98 ± 5 / 98 ± 5 | 752 / 256 |

Tiempo total: 946.2 s en 2 hilos. Detalle por fase en `results.csv`.
