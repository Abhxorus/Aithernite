# Aprendizaje continuo v8.3 — aprender, retener, adaptarse, transferir

Programa: `apps/drhen_cl_bench.cpp`. Resultados: `reports/cl_bench/` (`summary.md`, `results.csv`, `curves.csv`,
`calibracion.csv`). 10 semillas, cada una con su propio mundo (reglas, combinaciones reservadas y cambio).
≈ 6 min en 2 hilos.

## La tarea

- **Mundo de puertas.** Cada puerta tiene color (8) y forma (8) y está en un castillo (tarea A) o en una cueva
  (tarea B). La respuesta es una de 16 palancas (4 colores × 4 posiciones). Las dos tareas usan **los mismos
  símbolos** con reglas distintas: solo el símbolo de lugar, al inicio de la secuencia, dice cuál aplica. Así
  compiten por los mismos pesos y hay que recordar el contexto entre distractores (8 símbolos por ejemplo).
- **Regla factorizada.** El color de la palanca depende solo del color de la puerta y su posición solo de la
  forma. 16 de las 64 combinaciones de cada lugar **nunca se entrenan** («reservadas»): una tabla no puede
  responderlas; una red que capte la estructura sí.
- **Fases.** A (6000 ejemplos) → B (6000) → medir A sin entrenarla (retención) → A' (3000; 2 de los 8 colores
  cambian de palanca) → medir todo.
- **Métodos.**
  - `secuencial`: ajuste fino ingenuo.
  - `repeticion`: la mitad de cada lote sale de un búfer de 1000 ejemplos pasados, que nunca se corrige.
  - `repeticion_contraste`: búfer indexado por situación, hasta 8 ejemplos por situación (768 como máximo). Cuando
    llega una etiqueta distinta para la misma situación, los ejemplos viejos se borran. Es la misma idea que los
    apuntes con contraste de Agent Lab.
  - `tabla`: memoria externa pura (situación → última respuesta vista).
- **Arquitecturas.** MLP, GRU y TinyGPT, con ≈ 27 000 parámetros cada una. La tasa de aprendizaje se calibró en
  los mundos 1001 y 1002 (MLP 0,01; GRU 0,01; TinyGPT 0,003).

## Resultados (medias de 10 semillas; azar = 6 %)

| | Tabla | Secuencial | Repetición | Repetición con contraste |
|---|---|---|---|---|
| Ejemplos hasta 90 % en A (mediana) | 256 | 750–1760 | 750–1260 | 750–1260 |
| A reservadas (nunca vistas) | 0 % | 100 % | 100 % | 100 % |
| A después de aprender B | 100 % | **5–6 %** | 99–100 % | 98–100 % |
| Ejemplos hasta 90 % en lo cambiado (A') | 256 | 752 | 1000–2500, y 1–3 de 10 nunca llegan | **512** |
| Cambiadas vistas al final | 100 % | 100 % | 80–83 % | 100 % |
| Cambio generalizado a combinaciones nunca vistas | 10 % | 86–89 % | 54–72 % | 70–87 % |
| B al final (tras A') | 100 % | **7–16 %** | 97–99 % | 99–100 % |

Por arquitectura, en el último método: MLP y GRU generalizan el cambio al 85–87 %; TinyGPT al 70 % y pierde
algo en las reservadas sin cambio (79 %). TinyGPT tarda más en aprender A (1264–1760 ejemplos frente a 750–1008).

Coste: el cambio de pesos alcanza a la mayoría de los parámetros. La fracción efectiva que carga el cambio es
0,4–0,7: aprender algo nuevo, aunque sea pequeño (2 colores en A'), mueve casi toda la red.

## Lectura

1. **El olvido catastrófico es real y total.** Sin memoria, aprender la cueva borra el castillo (de 100 % a 5 %),
   y adaptarse al cambio borra la cueva (de 100 % a 7–16 %). Pasa igual con las tres arquitecturas: la
   arquitectura no protege contra el olvido.
2. **Repetir desde una memoria de ejemplos lo evita casi por completo** (≈ 99 % de retención), con las tres
   arquitecturas.
3. **Una memoria que no se corrige estorba cuando el mundo cambia.** La repetición ingenua sigue repasando la
   regla vieja: se queda en 80–83 % en lo cambiado y a veces nunca llega al 90 %. Con contraste (lo nuevo borra
   lo viejo de la misma situación) se adapta **más rápido que el entrenamiento secuencial** (512 frente a 752
   ejemplos) y conserva la cueva al 99–100 %. Es la confirmación más directa, en condiciones controladas, del
   diseño «apuntes con contraste» de Agent Lab.
4. **Tabla frente a red: cada una tiene lo que a la otra le falta.** La tabla aprende y se adapta al instante y
   no olvida, pero no generaliza (0–10 % en lo nunca visto). Las redes generalizan la regla factorizada (100 %) y,
   en buena parte, también el cambio (70–89 %). Esto apoya combinar memoria externa y red (C3 en Agent Lab), en vez
   de elegir una.
5. **La arquitectura vuelve a importar poco.** En retención y adaptación, el método de memoria decide; MLP y GRU
   empatan; TinyGPT es algo más lento y generaliza algo peor con este tamaño de datos.
6. **Aprender cambia casi todo.** Con descenso de gradiente y Adam el cambio se reparte por la mayoría de los
   pesos. La idea original de «ajustar solo lo que se usó y dejar lo demás intacto» no ocurre sola: necesita un
   mecanismo explícito (máscaras, adaptadores o expertos). Es una candidata clara para el siguiente experimento,
   ahora que esta métrica existe.

## Límites (para no sobreinterpretar)

- La generalización de A es demasiado fácil (100 % en todas las redes): no discrimina arquitecturas. Una regla no
  aditiva o con más ruido la haría más exigente.
- Un solo tipo de cambio (2 colores) y una sola secuencia de fases.
- La tasa de aprendizaje se calibró con el método secuencial y se usa en todos.
- La tabla tiene memoria perfecta y sin límite de situaciones. Con un mundo más grande que la memoria disponible
  la comparación cambiaría.
- El cambio de pesos se mide sobre todos los parámetros. No se separó cuánto cambio fue útil y cuánto ruido de
  Adam.

## Errores corregidos durante el desarrollo

- La primera versión usaba símbolos distintos para cada tarea. No había olvido ni siquiera en secuencial: la tarea
  no medía nada. Ahora las dos tareas comparten símbolos.
- El búfer con contraste guardaba un solo ejemplo por situación (96 frente a 1000), lo que lo perjudicaba
  injustamente. Ahora guarda hasta 8 (768).
- La evaluación solo ocurría cada 2000 ejemplos (lote de 16 frente a un múltiplo de 250), y los «ejemplos hasta
  90 %» salían siempre 2000. Ahora se evalúa al cruzar cada múltiplo de 250.
