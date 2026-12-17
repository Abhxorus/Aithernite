# Identidad de situaciones v8.5 — ¿reconoce la memoria «la misma situación» sin que se la den?

Programa: `apps/drhen_identity_bench.cpp`. Resultados: `reports/identity_bench/` (configuración base) y
`reports/identity_bench_f*_wd*` (pruebas de robustez). 10 semillas; 7 s por ejecución.

## Por qué

En v8.3 y v8.4 la memoria recibía la identidad exacta de cada situación. Aquí recibe solo lo que se observa: 6
atributos, de los que 3 importan (lugar, color, forma) y 3 no (material, iluminación, posición), que cambian en cada
observación. La memoria tiene que reconocer la misma situación con otra apariencia, no confundir situaciones
parecidas y rechazar lo desconocido.

## Diseño

1. **Fase 1:** una red MLP aprende la regla antigua (colores 0–5, ambos lugares) y se congela. Acierta el 100 %.
2. **Fase 2:** la regla del castillo cambia para 2 colores. Solo la memoria recibe 3 observaciones de cada una de
   las 16 situaciones cambiadas (48 recuerdos), cada una con atributos irrelevantes distintos.
3. **Prueba**, siempre con atributos irrelevantes nuevos:
   - **cambiadas (A):** recuperar el recuerdo y responder con la regla nueva;
   - **engañosas (B):** mismos colores y formas pero en la cueva, que no cambió; la memoria debe rechazar;
   - **desconocidas (D):** colores 6–7, nunca vistos; la memoria debe rechazar;
   - **sin cambio:** castillo con otros colores; la memoria debe rechazar porque la red ya sabe.
4. **Memorias:**
   - **exacta:** recibe la identidad; es el techo.
   - **cruda:** cuenta cuántos de los 6 atributos coinciden, sin saber cuáles importan.
   - **aprendida:** usa la capa oculta de la red congelada como clave y compara por similitud coseno.
5. **Umbral:** cada memoria barre varios. El elegido se fija en semillas de calibración aparte (1001–1003).
6. **Sistema:** si la memoria recupera, responde la memoria; si rechaza, responde la red.

## Resultados (10 semillas)

| Memoria (umbral elegido) | Recupera bien las cambiadas | Falsa asociación: engañosas / desconocidas / sin cambio | Acierto del sistema |
|---|---|---|---|
| Red sola | — (0 % en cambiadas) | — | 67 % (100 % salvo en cambiadas) |
| Exacta (techo) | 100 % | 0 / 0 / 0 % | **100 %** |
| Cruda (≥ 5 de 6 iguales) | 37 % | 5 / 3 / 9 % | 72 % |
| Aprendida (coseno ≥ 0,98) | 100 % | 0 / 0 / 2 % | **99 %** |

Con umbrales más laxos la memoria cruda confunde casi todo: con ≥ 3 de 6 iguales, el 100 % de las engañosas y el
90 % de las desconocidas. No existe un umbral que funcione: la apariencia irrelevante pesa tanto como lo que
importa.

**Robustez de la memoria aprendida** (falsas asociaciones en «sin cambio»):

| Fase 1 | Coseno ≥ 0,80 | ≥ 0,90 | ≥ 0,95 | ≥ 0,98 |
|---|---|---|---|---|
| 250 lotes, sin decay (base) | 61 % | 28 % | 3 % | 2 % |
| 1000 lotes, sin decay | 98 % | 78 % | 30 % | 6 % |
| 1000 lotes, decay 0,1 | 92 % | 49 % | 18 % | 6 % |
| 4000 lotes, decay 0,1 | 76 % | 39 % | 11 % | 2 % |

## Lectura

1. **Una representación aprendida de las consecuencias resuelve casi todo el problema de identidad en este
   mundo.** Ignora los atributos irrelevantes (100 % de recuperación pese a la apariencia distinta), separa
   contextos con reglas distintas (0 % de falsas asociaciones castillo↔cueva) y rechaza lo nunca visto. El
   sistema llega al 99 %, frente al 100 % con la identidad dada.
2. **Comparar atributos a lo bruto no sirve.** Sin saber qué importa, la apariencia confunde tanto como el
   contenido. Esto justifica aprender la representación en vez de diseñar reglas de similitud.
3. **La debilidad prevista apareció.** La red aprende de las consecuencias, así que dos situaciones que antes
   llevaban al mismo resultado (colores con la misma palanca) quedan casi en el mismo punto de la representación.
   Con umbrales laxos se confunden (hasta 98 % de falsas asociaciones). Solo un umbral muy estricto las separa, y
   en alguna semilla falla. Dicho de otro modo: **la memoria aprendida no distingue bien situaciones que hasta
   ahora se comportaban igual, justo cuando una de ellas cambia.** Es el problema de fondo de aprender identidad
   desde las consecuencias.
4. **El umbral estricto tiene un precio oculto.** Funciona porque aquí las consultas son exactamente las
   situaciones guardadas. Una variante con algún atributo relevante distinto quedaría rechazada, y la memoria no
   generalizaría a situaciones vecinas. Esa prueba no se hizo.
5. La búsqueda es lineal y barata con 48 recuerdos. Con miles haría falta un índice, pero no es un problema
   todavía.

## Límites

- La red que da la representación se entrenó en el mismo mundo donde se define qué es relevante. En un mundo nuevo,
  con atributos que antes no importaban y ahora sí, la representación los habría aprendido a ignorar: sería
  ciega justo a lo que cambió.
- Solo hay una forma de cambio (el color dentro de un lugar). Los escenarios C (reglas parcialmente compartidas)
  y E (cambios parciales con identidad aprendida) y los errores correlacionados quedan para la próxima versión.
- La memoria aprendida usa una red congelada. Si la red siguiera aprendiendo, las claves guardadas quedarían
  desfasadas; no se probó.

## v8.6: relevancia aprendida por atributo

La idea de desempatar con los atributos crudos se refinó. Comparar los crudos tal cual ya había fallado (la
apariencia pesa igual que lo importante), así que se ponderan por **la relevancia que la propia red asigna a cada
atributo**: la fracción de predicciones que cambian al sustituir ese atributo por otro valor (512 situaciones de
entrenamiento, sin etiquetas nuevas).

Relevancia medida (media de 10 semillas):

| lugar | color | forma | material | iluminación | posición |
|---|---|---|---|---|---|
| 97 % | 85 % | 87 % | 0 % | 0 % | 0 % |

Dos memorias nuevas:

- **relevancia:** coincidencia de atributos ponderada por esa relevancia.
- **híbrida:** la representación aprendida propone candidatos (coseno ≥ 0,80) y la coincidencia ponderada decide.

| Memoria | Recupera bien las cambiadas | Falsa asociación: engañosas / desconocidas / sin cambio | Acierto del sistema |
|---|---|---|---|
| Exacta (techo) | 100 % | 0 / 0 / 0 % | 100 % |
| Aprendida (coseno ≥ 0,98) | 100 % | 0 / 0 / 2 % | 99 % |
| **Relevancia** (cualquier umbral entre 0,70 y 0,99) | 100 % | 0 / 0 / 0 % | **100 %** |
| **Híbrida** (cualquier umbral entre 0,70 y 0,99) | 100 % | 0 / 0 / 0 % | **100 %** |

El resultado se mantiene igual con 1000 o 4000 lotes de fase 1 y con weight decay 0,1
(`reports/identity_bench_f*_wd*`).

**Lectura:**

1. **La red descubrió qué atributos importan y la memoria lo aprovecha.** Con esa relevancia, la memoria iguala a la
   identidad dada. Ya no depende de un umbral delicado: funciona con cualquiera entre 0,70 y 0,99.
2. **Resuelve la debilidad de v8.5.** Dos colores con la misma consecuencia se parecían en la representación, pero el
   color, como atributo, sí importa. Si una situación tiene otro color, es otra situación, aunque hoy lleve a la misma
   palanca. Se pasa de razonar sobre valores («este color se comporta como aquel») a razonar sobre dimensiones
   («el color importa»).
3. **La memoria híbrida no aporta nada sobre la de relevancia** en este mundo. La representación aprendida queda como
   filtro opcional.

**Límites, más importantes que el resultado:**

- **Necesita observaciones divididas en atributos.** Aquí cada atributo llega en su propia ranura. Con
  observaciones sin estructura (una imagen, un texto libre) no hay atributos que ponderar, y habría que aprender
  antes esa división. Este 100 % no se traslada sin más a datos reales.
- **Sigue ciego a lo que antes no importaba.** Iluminación tiene relevancia 0. Si mañana la iluminación decidiera
  qué palanca abre, esta memoria fundiría «luz encendida» y «luz apagada» en un solo recuerdo y respondería mal la
  mitad de las veces. La señal para detectarlo existe: dos recuerdos que coinciden en todo lo relevante pero tienen
  respuestas distintas. Re-estimar la relevancia cuando aparece esa contradicción es el siguiente experimento
  natural.
- La relevancia se mide una vez, con la red congelada. No se probó que se actualice sola.
