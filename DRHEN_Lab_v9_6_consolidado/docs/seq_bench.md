# Batería secuencial v8.2 — MLP, GRU y TinyGPT con supervisión comparable

Programa: `apps/drhen_seq_bench.cpp`. Modelos: `include/drhen/tf/models.hpp` (MLP, GRU) y `tiny_gpt.hpp`.
Corpus: `include/drhen/tf/corpus.hpp`. Resultados: `reports/seq_bench/` (`summary.md`, `results.csv`, `calibracion.csv`).

## Qué se corrigió respecto a v8.1 (revisión externa con ChatGPT)

| Problema | Corrección |
|---|---|
| El presupuesto contaba predicciones de todas las posiciones de la ventana; con contexto 16 solo 1 de 16 veía el contexto completo | Presupuesto = **decisiones con contexto completo** (una ventana = una decisión) y dos modos: `sup_ultima` (pérdida solo en la última posición) y `sup_todas` |
| Las 5 semillas compartían el mismo corpus | **Cada semilla tiene corpus propios** de entrenamiento y de evaluación (10 semillas) |
| Solo se evaluaba la misma gramática | Tres evaluaciones: **misma** gramática con frases nuevas; **composicional** (12 pares sujeto-verbo y 12 verbo-objeto que nunca aparecen en entrenamiento); **otra** gramática con otras palabras |
| Comparación SNN contra transformer con señales distintas | Las tres arquitecturas se entrenan con entropía cruzada **y** con solo recompensa ±1 (REINFORCE con línea base), la señal de las SNN |
| Arquitecturas de tamaños distintos | Las tres con ≈ 27 000 parámetros |
| Hiperparámetros elegidos a ojo | Tasa de aprendizaje calibrada por arquitectura y contexto en corpus aparte (1001/2001), nunca en los de evaluación |

Cada configuración tiene 10 semillas. Las diferencias se dan pareadas por semilla, con IC 95 % por bootstrap.

## Resultados principales (acierto en «misma», media de 10 semillas)

| Contexto, decisiones | MLP (sup_ultima) | GRU (sup_ultima) | TinyGPT (sup_ultima) | Mejor con `sup_todas` | n-grama con retroceso |
|---|---|---|---|---|---|
| 2, 6000 | 50,7 % | **57,1 %** | 46,5 % | GRU 57,1 % | 59,4 % |
| 2, 50 000 | 58,6 % | 58,9 % | 58,6 % | MLP 59,0 % | 59,4 % |
| 16, 6000 | **63,6 %** | 58,3 % | 45,0 % | GRU 83,8 % | 85,5 % |
| 16, 50 000 | 85,7 % | 85,8 % | 82,3 % | GRU 86,1 % | 85,5 % |

Solo con recompensa ±1 (modo `refuerzo`), en todos los contextos y presupuestos:

| | MLP | GRU | TinyGPT |
|---|---|---|---|
| Acierto «misma» | 30–36 % | 24–34 % | 18–26 % |

Las SNN del paso 6 sacaron 27–34 % y su control MLP 37,6 %, con el mismo tipo de señal (protocolo distinto: evaluación en muestra).

## Lectura

1. **La señal de aprendizaje explica casi toda la diferencia que vimos con las SNN.** Con ±1, el MLP, la GRU y
   el transformer quedan en la misma franja que las SNN (18–36 %), y el transformer es el peor: varias semillas
   colapsan a decir siempre «espacio». Con la letra correcta, las tres arquitecturas suben 16–58 puntos. Es la
   evidencia más clara de esta batería.
2. **Con datos suficientes, la arquitectura casi no importa en esta tarea.** Con 50 000 decisiones las tres
   llegan al nivel del n-grama con retroceso, con diferencias de 0,1–0,6 puntos (salvo TinyGPT en `sup_ultima`,
   3,4 puntos por debajo).
3. **Con pocos datos sí importa, y la GRU y el MLP aprenden más rápido que el transformer.** Con 6000
   decisiones TinyGPT es el más lento en todas las condiciones supervisadas (10–19 puntos por debajo del mejor).
4. **Entrenar todas las posiciones de la ventana ayuda mucho cuando hay pocos datos y contexto largo**
   (+19 a +26 puntos con contexto 16 y 6000 decisiones), y casi nada en el resto. La corrección A de la
   revisión era importante: cambia la conclusión en esa condición.
5. **Generalización composicional.** Con contexto 16 y 50 000 decisiones, en los caracteres de un par nunca
   visto el MLP pierde 6,6 puntos (el n-grama, 7,3). La GRU pierde 3,1 y TinyGPT 3,2 (`sup_ultima`). La GRU y el
   transformer recombinan algo mejor que una tabla. Advertencia: los caracteres comparados no son exactamente
   los mismos (en «misma» se cuentan todos los verbos y objetos; en «composicional», solo la palabra del par
   reservado).
6. **Otra gramática: no hay transferencia.** Todo queda en 30–34 %, al nivel del n-grama (31,6 %): lo único
   que se transfiere son estadísticas de letras del español sin acentos.
7. **Corrección a v8.1:** allí escribí que el transformer, con contexto largo, generalizaba mejor que el n-grama.
   Con presupuesto contado en decisiones, corpus independientes y tamaños igualados, el MLP y la GRU hacen lo
   mismo o mejor. Esa capacidad no es propia del transformer.

## Detalles técnicos

- Desnormales: el primer intento de la batería se volvió unas 6 veces más lento en la calibración. Con la tasa
  0,03 algunos entrenamientos generaban números desnormales, que en x86 son muy lentos. Ahora cada hilo activa
  «flush-to-zero» y «denormals-are-zero».
- En el modo `refuerzo` los bits no significan mucho: la política se vuelve casi determinista y asigna
  probabilidad casi nula a la respuesta correcta cuando falla.
- La misma tasa calibrada se usa en todos los modos y presupuestos. Otra tasa podría favorecer al modo
  `refuerzo` o a presupuestos pequeños; no se exploró.
- Tiempo: 30 min en 2 hilos (360 corridas y 24 de calibración).

## Qué falta

- SNN con lectura por entropía cruzada en la misma batería: el siguiente paso acordado.
- Más arquitecturas o tamaños solo si una tarea lo pide. En esta, todas se saturan contra el n-grama.
- Una tarea donde la memoria de largo plazo sea indispensable: aquí 16 caracteres bastan.
