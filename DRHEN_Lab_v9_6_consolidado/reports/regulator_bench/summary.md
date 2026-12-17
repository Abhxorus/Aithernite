# Regulador contextual v8.7 — descubrir que un atributo empezó a importar

Semillas: 10. Flujo de 1500 observaciones con 5 % de ruido aleatorio; evaluación cada 100 sobre todas las situaciones conocidas × 4 iluminaciones. «Detecta» = observaciones del flujo hasta 90 % en las situaciones cambiadas (las peticiones activas no cuentan como flujo, se informan aparte). Situaciones posibles: 96 (2 lugares × 6 colores × 8 formas).

## A. La iluminación importa en todas partes (96 situaciones dependen)

| Variante | Acierto | Cambiadas | Sin cambio | Detecta | Divisiones correctas / faltantes / por atributo equivocado / innecesarias | Peticiones | Memoria |
|---|---|---|---|---|---|---|---|
| red_congelada | 50 ± 0 % | 0 ± 0 % | 100 ± 0 % | nunca (10 de 10 nunca) | — | — | pesos |
| relevancia_fija | 50 ± 0 % | 50 ± 5 % | 50 ± 5 % | nunca (10 de 10 nunca) | — | — | 1500 |
| red_reentrenada | 65 ± 7 % | 58 ± 9 % | 72 ± 9 % | nunca (10 de 10 nunca) | relevancia de iluminación tras reentrenar: 30 ± 9 % | — | pesos |
| division | 89 ± 1 % | 89 ± 2 % | 89 ± 3 % | 1500 (5 de 10 nunca) | 80.0 / 9.2 / 6.8 / 0.0 | 0 | 1500 |
| division_compartida | 92 ± 2 % | 93 ± 2 % | 92 ± 3 % | 1300 (2 de 10 nunca) | 86.7 / 2.5 / 6.8 / 0.0 | 0 | 1500 |
| division_activa | 91 ± 1 % | 92 ± 2 % | 91 ± 2 % | 1400 (1 de 10 nunca) | 84.2 / 7.3 / 4.5 / 0.0 | 400 | 1900 |

`division` divide por: material 4.2, iluminación 80.0, posición 2.6 (situaciones por semilla).
`division_compartida` divide por: material 4.4, iluminación 86.7, posición 2.4 (situaciones por semilla).
`division_activa` divide por: material 2.3, iluminación 84.2, posición 2.2 (situaciones por semilla).

## B. Importa solo en el castillo (48 situaciones dependen)

| Variante | Acierto | Cambiadas | Sin cambio | Detecta | Divisiones correctas / faltantes / por atributo equivocado / innecesarias | Peticiones | Memoria |
|---|---|---|---|---|---|---|---|
| red_congelada | 75 ± 0 % | 0 ± 0 % | 100 ± 0 % | nunca (10 de 10 nunca) | — | — | pesos |
| relevancia_fija | 75 ± 0 % | 50 ± 9 % | 83 ± 3 % | nunca (10 de 10 nunca) | — | — | 1500 |
| red_reentrenada | 86 ± 5 % | 68 ± 8 % | 92 ± 5 % | nunca (10 de 10 nunca) | relevancia de iluminación tras reentrenar: 18 ± 7 % | — | pesos |
| division | 95 ± 1 % | 90 ± 3 % | 97 ± 1 % | 1400 (4 de 10 nunca) | 40.4 / 4.0 / 3.6 / 0.0 | 0 | 1500 |
| division_compartida | 96 ± 1 % | 92 ± 2 % | 97 ± 1 % | 1300 (2 de 10 nunca) | 43.4 / 1.0 / 3.6 / 0.2 | 0 | 1500 |
| division_activa | 97 ± 1 % | 94 ± 1 % | 97 ± 1 % | 1300 | 43.4 / 2.6 / 2.0 / 0.0 | 400 | 1900 |

`division` divide por: material 2.2, iluminación 40.4, posición 1.4 (situaciones por semilla).
`division_compartida` divide por: material 2.1, iluminación 43.6, posición 1.5 (situaciones por semilla).
`division_activa` divide por: material 0.9, iluminación 43.4, posición 1.1 (situaciones por semilla).

## C. Importa solo en el castillo y para un color (8 situaciones dependen)

| Variante | Acierto | Cambiadas | Sin cambio | Detecta | Divisiones correctas / faltantes / por atributo equivocado / innecesarias | Peticiones | Memoria |
|---|---|---|---|---|---|---|---|
| red_congelada | 96 ± 0 % | 0 ± 0 % | 100 ± 0 % | nunca (10 de 10 nunca) | — | — | pesos |
| relevancia_fija | 96 ± 0 % | 45 ± 17 % | 98 ± 1 % | nunca (10 de 10 nunca) | — | — | 1500 |
| red_reentrenada | 99 ± 1 % | 87 ± 15 % | 100 ± 0 % | 1000 (2 de 10 nunca) | relevancia de iluminación tras reentrenar: 5 ± 2 % | — | pesos |
| division | 99 ± 1 % | 90 ± 12 % | 100 ± 0 % | 1300 (3 de 10 nunca) | 7.2 / 0.2 / 0.6 / 0.1 | 0 | 1500 |
| division_compartida | 99 ± 0 % | 90 ± 12 % | 100 ± 0 % | 1200 (3 de 10 nunca) | 7.3 / 0.1 / 0.6 / 0.2 | 0 | 1500 |
| division_activa | 100 ± 0 % | 93 ± 8 % | 100 ± 0 % | 1200 (3 de 10 nunca) | 7.6 / 0.2 / 0.2 / 0.0 | 400 | 1900 |

`division` divide por: material 0.4, iluminación 7.3, posición 0.2 (situaciones por semilla).
`division_compartida` divide por: material 0.4, iluminación 7.5, posición 0.2 (situaciones por semilla).
`division_activa` divide por: material 0.0, iluminación 7.6, posición 0.2 (situaciones por semilla).

## D. Nada cambia; las observaciones con posición 3 mienten siempre igual (0 situaciones dependen)

| Variante | Acierto | Cambiadas | Sin cambio | Detecta | Divisiones correctas / faltantes / por atributo equivocado / innecesarias | Peticiones | Memoria |
|---|---|---|---|---|---|---|---|
| red_congelada | 100 ± 0 % | — | 100 ± 0 % | — | — | — | pesos |
| relevancia_fija | 97 ± 2 % | — | 97 ± 2 % | — | — | — | 1500 |
| red_reentrenada | 90 ± 4 % | — | 90 ± 4 % | — | relevancia de iluminación tras reentrenar: 3 ± 1 % | — | pesos |
| division | 82 ± 2 % | — | 82 ± 2 % | — | 0.0 / 0.0 / 0.0 / 63.9 | 0 | 1500 |
| division_compartida | 78 ± 2 % | — | 78 ± 2 % | — | 0.0 / 0.0 / 0.0 / 81.5 | 0 | 1500 |
| division_activa | 82 ± 2 % | — | 82 ± 2 % | — | 0.0 / 0.0 / 0.0 / 68.5 | 400 | 1900 |

`division` divide por: material 2.9, iluminación 2.0, posición 59.0 (situaciones por semilla).
`division_compartida` divide por: material 2.7, iluminación 1.5, posición 77.3 (situaciones por semilla).
`division_activa` divide por: material 1.3, iluminación 15.3, posición 51.9 (situaciones por semilla).

«Divisiones»: al final, por situación: correcta = depende de la iluminación y se dividió por iluminación; faltante = depende y no se dividió; equivocada = depende pero se dividió por otro atributo; innecesaria = no depende y se dividió. Medias por semilla.

Tiempo total: 86.1 s en 2 hilos.
