# Aprendizaje continuo v8.3 — aprender, retener, adaptarse, transferir

Semillas: 10 (cada una con su propio mundo: reglas, combinaciones reservadas y cambio). Presupuestos: A 6000, B 6000, A' 3000 ejemplos; lote 16 (+16 de repetición). Umbral de aprendizaje: 90 %, medido cada 250 ejemplos. Tasa de aprendizaje calibrada en mundos 1001-1002: MLP 0.01, GRU 0.01, TinyGPT 0.003. Parámetros ≈ 27136 por red.

Azar: 6 % (1 de 16). Las «reservadas» son combinaciones nunca entrenadas: solo se aciertan entendiendo la regla factorizada.

## 1. Aprender y transferir (fase A)

| Aprendiz | Método | Ejemplos hasta 90 % (mediana) | A vistas | A reservadas |
|---|---|---|---|---|
| tabla | memoria_externa | 256 | 100 ± 0 % | 0 ± 0 % |
| mlp | secuencial | 1008 | 100 ± 0 % | 100 ± 0 % |
| gru | secuencial | 1008 | 100 ± 0 % | 100 ± 0 % |
| tinygpt | secuencial | 1760 | 100 ± 0 % | 100 ± 0 % |
| mlp | repeticion | 1008 | 100 ± 0 % | 100 ± 0 % |
| gru | repeticion | 752 | 100 ± 0 % | 100 ± 0 % |
| tinygpt | repeticion | 1264 | 100 ± 0 % | 100 ± 0 % |
| mlp | repeticion_contraste | 752 | 100 ± 0 % | 100 ± 0 % |
| gru | repeticion_contraste | 752 | 100 ± 0 % | 100 ± 0 % |
| tinygpt | repeticion_contraste | 1264 | 100 ± 0 % | 100 ± 0 % |

## 2. Retener (A medida después de aprender B, sin volver a entrenar A)

| Aprendiz | Método | A al terminar A | A tras B | B vistas | B reservadas |
|---|---|---|---|---|---|
| tabla | memoria_externa | 100 ± 0 % | 100 ± 0 % | 100 ± 0 % | 1 ± 3 % |
| mlp | secuencial | 100 ± 0 % | 6 ± 4 % | 100 ± 0 % | 92 ± 12 % |
| gru | secuencial | 100 ± 0 % | 5 ± 3 % | 100 ± 0 % | 93 ± 10 % |
| tinygpt | secuencial | 100 ± 0 % | 5 ± 3 % | 100 ± 0 % | 90 ± 10 % |
| mlp | repeticion | 100 ± 0 % | 99 ± 1 % | 100 ± 0 % | 80 ± 14 % |
| gru | repeticion | 100 ± 0 % | 100 ± 1 % | 100 ± 0 % | 82 ± 14 % |
| tinygpt | repeticion | 100 ± 0 % | 99 ± 1 % | 100 ± 0 % | 65 ± 19 % |
| mlp | repeticion_contraste | 100 ± 0 % | 99 ± 1 % | 100 ± 0 % | 82 ± 13 % |
| gru | repeticion_contraste | 100 ± 0 % | 100 ± 0 % | 100 ± 0 % | 83 ± 16 % |
| tinygpt | repeticion_contraste | 100 ± 0 % | 98 ± 3 % | 99 ± 1 % | 74 ± 8 % |

## 3. Adaptarse a un cambio de regla (A': 2 de los 8 colores cambian de palanca)

| Aprendiz | Método | Ejemplos hasta 90 % en lo cambiado | Cambiadas (vistas) | Sin cambio (vistas) | Cambiadas reservadas | Sin cambio reservadas | B al final |
|---|---|---|---|---|---|---|---|
| tabla | memoria_externa | 256 | 100 ± 0 % | 100 ± 0 % | 10 ± 13 % | 2 ± 4 % | 100 ± 0 % |
| mlp | secuencial | 752 | 100 ± 0 % | 100 ± 0 % | 89 ± 21 % | 95 ± 8 % | 16 ± 6 % |
| gru | secuencial | 752 | 100 ± 0 % | 100 ± 0 % | 86 ± 16 % | 90 ± 9 % | 9 ± 5 % |
| tinygpt | secuencial | 752 | 100 ± 0 % | 100 ± 0 % | 87 ± 21 % | 88 ± 8 % | 7 ± 3 % |
| mlp | repeticion | 2512 (3/10 no llegan en 3000) | 83 ± 5 % | 100 ± 0 % | 72 ± 23 % | 93 ± 6 % | 98 ± 1 % |
| gru | repeticion | 1008 (2/10 no llegan en 3000) | 80 ± 9 % | 100 ± 0 % | 58 ± 36 % | 93 ± 6 % | 99 ± 1 % |
| tinygpt | repeticion | 2000 (1/10 no llegan en 3000) | 83 ± 14 % | 100 ± 0 % | 54 ± 32 % | 86 ± 7 % | 97 ± 3 % |
| mlp | repeticion_contraste | 512 | 100 ± 0 % | 100 ± 0 % | 85 ± 25 % | 92 ± 7 % | 100 ± 1 % |
| gru | repeticion_contraste | 512 | 100 ± 0 % | 100 ± 0 % | 87 ± 22 % | 89 ± 7 % | 100 ± 0 % |
| tinygpt | repeticion_contraste | 512 | 100 ± 0 % | 100 ± 1 % | 70 ± 27 % | 79 ± 15 % | 99 ± 1 % |

«Cambiadas reservadas»: combinaciones nunca vistas cuyo color cambió. Solo se aciertan si el cambio aprendido en las vistas se generaliza.

## 4. Coste de aprender

| Aprendiz | Método | s/corrida | Memoria guardada (ejemplos o entradas) | Cambio relativo de pesos A / B / A' | Fracción efectiva de pesos que cargan el cambio A / B / A' |
|---|---|---|---|---|---|
| tabla | memoria_externa | 0.0 | 96 | — | — |
| mlp | secuencial | 5.3 | 0 | 2.17 / 0.79 / 0.52 | 0.67 / 0.63 / 0.67 |
| gru | secuencial | 4.2 | 0 | 1.36 / 0.74 / 0.43 | 0.61 / 0.59 / 0.64 |
| tinygpt | secuencial | 5.8 | 0 | 0.85 / 0.43 / 0.30 | 0.41 / 0.54 / 0.60 |
| mlp | repeticion | 8.3 | 1000 | 2.15 / 0.88 / 0.39 | 0.67 / 0.61 / 0.61 |
| gru | repeticion | 6.6 | 1000 | 1.34 / 0.75 / 0.37 | 0.62 / 0.59 / 0.60 |
| tinygpt | repeticion | 9.5 | 1000 | 0.82 / 0.49 / 0.22 | 0.39 / 0.52 / 0.56 |
| mlp | repeticion_contraste | 8.3 | 768 | 2.17 / 0.88 / 0.33 | 0.68 / 0.61 / 0.60 |
| gru | repeticion_contraste | 6.6 | 768 | 1.35 / 0.77 / 0.27 | 0.63 / 0.60 / 0.63 |
| tinygpt | repeticion_contraste | 9.2 | 768 | 0.81 / 0.49 / 0.18 | 0.39 / 0.54 / 0.59 |

Fracción efectiva = (Σ|Δ|)² / (N·ΣΔ²): 1 si todos los pesos cambian por igual, cercana a 0 si el cambio se concentra en pocos.

## 5. Comparaciones pareadas (puntos porcentuales, IC 95 % por bootstrap sobre semillas)

| Comparación | Diferencia | IC 95 % | Lectura |
|---|---|---|---|
| mlp: retención A tras B, repetición − secuencial | +93.0 | [+90.6, +95.6] | primero mayor |
| mlp: cambiadas en A', contraste − repetición | +16.9 | [+13.8, +19.6] | primero mayor |
| mlp: cambiadas reservadas, contraste − tabla | +75.0 | [+56.2, +90.6] | primero mayor |
| mlp: A reservadas, contraste − tabla | +100.0 | [+100.0, +100.0] | primero mayor |
| gru: retención A tras B, repetición − secuencial | +94.7 | [+92.7, +96.8] | primero mayor |
| gru: cambiadas en A', contraste − repetición | +20.2 | [+15.4, +26.0] | primero mayor |
| gru: cambiadas reservadas, contraste − tabla | +76.9 | [+63.7, +90.0] | primero mayor |
| gru: A reservadas, contraste − tabla | +100.0 | [+100.0, +100.0] | primero mayor |
| tinygpt: retención A tras B, repetición − secuencial | +94.3 | [+92.4, +96.1] | primero mayor |
| tinygpt: cambiadas en A', contraste − repetición | +17.3 | [+10.2, +27.1] | primero mayor |
| tinygpt: cambiadas reservadas, contraste − tabla | +60.0 | [+45.0, +74.4] | primero mayor |
| tinygpt: A reservadas, contraste − tabla | +100.0 | [+100.0, +100.0] | primero mayor |
| GRU − MLP: A reservadas (contraste) | +0.0 | [+0.0, +0.0] | sin diferencia demostrable |
| TinyGPT − MLP: A reservadas (contraste) | +0.0 | [+0.0, +0.0] | sin diferencia demostrable |
| TinyGPT − GRU: A reservadas (contraste) | +0.0 | [+0.0, +0.0] | sin diferencia demostrable |

Tiempo total: 366.9 s en 2 hilos. Curvas en `curves.csv`, detalle en `results.csv`.
