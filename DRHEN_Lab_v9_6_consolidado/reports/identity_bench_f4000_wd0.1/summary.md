# Identidad de situaciones v8.5 — ¿reconoce la memoria «la misma situación» sin que se la den?

Fase 1: 4000 lotes de 32, weight decay 0.1. Semillas: 10. Red MLP (48 recuerdos en memoria por semilla: 16 situaciones cambiadas × 3 observaciones). Acierto de la red en la regla antigua tras la fase 1: 100 ± 0 %.

Tipos de consulta (todas con atributos irrelevantes nuevos):

- **cambiadas** (escenario A): situaciones guardadas en memoria con otra apariencia; hay que recuperarlas y responder con la regla nueva.
- **engañosas** (escenario B): mismos colores y formas, pero en la cueva, donde la regla no cambió; la memoria debe rechazar.
- **desconocidas** (escenario D): colores nunca vistos; la memoria debe rechazar.
- **sin_cambio**: castillo con colores no cambiados; la memoria debe rechazar (la red ya sabe).

## Red sola (sin memoria)

| Cambiadas | Engañosas | Sin cambio |
|---|---|---|
| 0 ± 0 % | 100 ± 0 % | 100 ± 0 % |

La red congelada sigue con la regla antigua: falla las cambiadas (salvo coincidencias) y acierta el resto.

## Relevancia que la red asigna a cada atributo

Fracción de predicciones que cambian al sustituir el atributo (media de semillas):

| lugar | color | forma | material | iluminación | posición | 
|---|---|---|---|---|---|
| 96 ± 4 % | 85 ± 2 % | 85 ± 2 % | 0 ± 0 % | 0 ± 0 % | 0 ± 0 % | 

## Memorias, todos los umbrales

| Memoria | Umbral | Recupera bien las cambiadas | Falsa asociación: engañosas | Falsa asociación: desconocidas | Falsa asociación: sin cambio | Acierto del sistema (conocidas) | Cobertura | Precisión al responder |
|---|---|---|---|---|---|---|---|---|
| exacta | identidad dada | 100 ± 0 % | 0 ± 0 % | 0 ± 0 % | 0 ± 0 % | 100 ± 0 % | 29 ± 0 % | 100 ± 0 % |
| cruda | ≥ 3 de 6 atributos iguales | 52 ± 4 % | 100 ± 0 % | 91 ± 2 % | 100 ± 0 % | 28 ± 3 % | 98 ± 1 % | 23 ± 3 % |
| cruda | ≥ 4 de 6 atributos iguales | 52 ± 4 % | 62 ± 6 % | 44 ± 7 % | 84 ± 5 % | 44 ± 4 % | 71 ± 3 % | 28 ± 4 % |
| cruda **(elegido)** | ≥ 5 de 6 atributos iguales | 41 ± 3 % | 5 ± 3 % | 4 ± 2 % | 12 ± 6 % | 73 ± 1 % | 22 ± 2 % | 56 ± 4 % |
| cruda | ≥ 6 de 6 atributos iguales | 6 ± 2 % | 0 ± 0 % | 0 ± 0 % | 0 ± 0 % | 62 ± 1 % | 2 ± 1 % | 100 ± 0 % |
| aprendida | coseno ≥ 0.80 | 100 ± 0 % | 0 ± 0 % | 50 ± 7 % | 77 ± 17 % | 88 ± 5 % | 54 ± 4 % | 64 ± 9 % |
| aprendida | coseno ≥ 0.90 | 100 ± 0 % | 0 ± 0 % | 43 ± 18 % | 39 ± 25 % | 93 ± 5 % | 46 ± 6 % | 70 ± 9 % |
| aprendida | coseno ≥ 0.95 | 100 ± 0 % | 0 ± 0 % | 6 ± 10 % | 10 ± 12 % | 98 ± 2 % | 32 ± 3 % | 93 ± 8 % |
| aprendida **(elegido)** | coseno ≥ 0.98 | 100 ± 0 % | 0 ± 0 % | 0 ± 0 % | 2 ± 8 % | 99 ± 2 % | 29 ± 1 % | 99 ± 4 % |
| aprendida | coseno ≥ 0.99 | 100 ± 0 % | 0 ± 0 % | 0 ± 0 % | 2 ± 8 % | 99 ± 2 % | 29 ± 1 % | 99 ± 4 % |
| relevancia **(elegido)** | coincidencia ponderada ≥ 0.70 | 100 ± 0 % | 0 ± 0 % | 0 ± 0 % | 0 ± 0 % | 100 ± 0 % | 29 ± 0 % | 100 ± 0 % |
| relevancia | coincidencia ponderada ≥ 0.80 | 100 ± 0 % | 0 ± 0 % | 0 ± 0 % | 0 ± 0 % | 100 ± 0 % | 29 ± 0 % | 100 ± 0 % |
| relevancia | coincidencia ponderada ≥ 0.90 | 100 ± 0 % | 0 ± 0 % | 0 ± 0 % | 0 ± 0 % | 100 ± 0 % | 29 ± 0 % | 100 ± 0 % |
| relevancia | coincidencia ponderada ≥ 0.95 | 100 ± 0 % | 0 ± 0 % | 0 ± 0 % | 0 ± 0 % | 100 ± 0 % | 29 ± 0 % | 100 ± 0 % |
| relevancia | coincidencia ponderada ≥ 0.99 | 100 ± 0 % | 0 ± 0 % | 0 ± 0 % | 0 ± 0 % | 100 ± 0 % | 29 ± 0 % | 100 ± 0 % |
| hibrida **(elegido)** | coincidencia ponderada ≥ 0.70 | 100 ± 0 % | 0 ± 0 % | 0 ± 0 % | 0 ± 0 % | 100 ± 0 % | 29 ± 0 % | 100 ± 0 % |
| hibrida | coincidencia ponderada ≥ 0.80 | 100 ± 0 % | 0 ± 0 % | 0 ± 0 % | 0 ± 0 % | 100 ± 0 % | 29 ± 0 % | 100 ± 0 % |
| hibrida | coincidencia ponderada ≥ 0.90 | 100 ± 0 % | 0 ± 0 % | 0 ± 0 % | 0 ± 0 % | 100 ± 0 % | 29 ± 0 % | 100 ± 0 % |
| hibrida | coincidencia ponderada ≥ 0.95 | 100 ± 0 % | 0 ± 0 % | 0 ± 0 % | 0 ± 0 % | 100 ± 0 % | 29 ± 0 % | 100 ± 0 % |
| hibrida | coincidencia ponderada ≥ 0.99 | 100 ± 0 % | 0 ± 0 % | 0 ± 0 % | 0 ± 0 % | 100 ± 0 % | 29 ± 0 % | 100 ± 0 % |

«(elegido)»: umbral escogido en semillas de calibración 1001-1003 (máximo acierto del sistema, penalizando falsas asociaciones), no en las de evaluación. Cobertura = fracción de todas las consultas en que la memoria responde; precisión = acierto cuando responde.

Coste: 48 recuerdos; búsqueda lineal ≈ 0.0001 ms/consulta (cruda) y 0.0038 ms/consulta (aprendida, sin contar el forward de la red).

Tiempo total: 122.2 s.
