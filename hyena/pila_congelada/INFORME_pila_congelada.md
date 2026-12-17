# ¿Congelar y extender evita el olvido? Prueba de la hipótesis 3DSC (fase 2) con Hyena

**Pregunta.** Si tras aprender una tarea se congela lo entrenado y la tarea siguiente se apoya en una capa nueva encima, ¿se evita el olvido catastrófico a un coste razonable, comparado con las alternativas habituales?

**Protocolo.** Las mismas cinco tareas de siempre (copy-48, copy-128, copia inversa, asociación, recuperación), mismos conjuntos de evaluación, AdamW reiniciado por fase. 3000 pasos por fase (la mitad que en el experimento anterior: todas las tareas menos la asociación llegan al 99 % antes de 2000 pasos). d_model 32, orden 2, ancho de filtro 16, lote 16, lr 3e-3. Semillas 101–103 (n = 3; "plain6_heads" tiene 2 semillas y EWC con λ=100 y 10000 una sola). Métrica: exactitud por símbolo con forzado de profesor.

| Configuración | Qué es |
|---|---|
| plain6 | Entrenamiento secuencial normal, 6 capas (mismo tamaño que stack). |
| plain2 | Igual con 2 capas (13 k parámetros). |
| plain6_heads | plain6 con una cabeza de salida por tarea (separa el efecto de la cabeza). |
| replay6 | plain6; el 30 % de los lotes es de una tarea anterior elegida al azar. |
| ewc | plain6 + penalización EWC (Fisher diagonal empírica), λ = 1000 (3 semillas), 100 y 10000 (1 semilla). |
| stack | 2 capas base para la tarea 1; cada tarea posterior añade 1 capa encima + cabeza propia; tras cada fase se congela todo lo entrenado (capas, cabeza y filas de embedding de símbolos ya usados). La tarea t se evalúa con las capas de las tareas 1..t y su cabeza. 39 808 parámetros. **Necesita saber la tarea (oráculo).** |

## Resultados (media ± sd entre semillas)

| Configuración | n | Precisión final media (5 tareas) | Olvido medio (T1–T4) |
|---|---|---|---|
| plain6 | 3 | 0.286 ± 0.016 | 0.789 ± 0.016 |
| plain2 | 3 | 0.301 ± 0.025 | 0.773 ± 0.033 |
| plain6_heads | 2 | 0.269 ± 0.010 | 0.811 ± 0.021 |
| ewc λ=1000 | 3 | 0.261 ± 0.022 | 0.784 ± 0.013 |
| ewc λ=100 / 10000 | 1 / 1 | 0.293 / 0.277 | 0.777 / 0.725 |
| **replay6 (30 %)** | 3 | **0.888 ± 0.022** | 0.040 ± 0.033 |
| **stack** | 3 | **0.723 ± 0.016** | **0.000 ± 0.000** |

Pila congelada, tras la fase 5 (media de 3 semillas): copy-48 1.000, copy-128 1.000, copia inversa 0.735, asociación 0.369, recuperación 0.514. La verificación de congelado (comparar bit a bit los pesos de cada fase con su estado final) dio **OK en las 3 semillas**.

## Lectura

1. **No olvidar funciona por construcción y está verificado.** La pila tiene olvido exactamente 0. El entrenamiento normal pierde ≈ 0.8 de lo aprendido con 2 o 6 capas y con o sin cabezas separadas; que la cabeza no sea la causa indica que el olvido está en las capas compartidas.
2. **Pero la pila aprende peor las tareas nuevas que un modelo entrenado desde cero.** Con una sola capa nueva sobre rasgos congelados de copia, la copia inversa se queda en 0.735 (plain llega a 1.000), la asociación en 0.369 (plain ≈ 0.6) y la recuperación en 0.514 (plain 1.000). No se observó transferencia positiva: los rasgos de las tareas de copia no ayudan a las demás y entrenar una sola capa limita. Es la tensión estabilidad-plasticidad, aquí medida.
3. **Replay (idealizado) gana a la pila en este banco:** 0.888 frente a 0.723, con olvido 0.04. Cuidado: aquí el replay regenera ejemplos nuevos de las tareas antiguas con su generador, sin buffer finito ni sesgo de muestreo. Con un buffer real y limitado, o sin acceso a datos antiguos, su ventaja sería menor. La pila no necesita datos antiguos, pero sí saber qué tarea es.
4. **EWC no ayudó en esta implementación sencilla** con ningún λ probado. Probablemente porque la Fisher empírica de una tarea ya resuelta (pérdida ≈ 0) es casi nula y no protege nada. No concluyo nada general sobre EWC.
5. **Coste:** la pila usa 39 808 parámetros (+6 % sobre plain6) y entrena más rápido por fase (~410 s por semilla frente a ~635 s de plain6), porque en cada fase solo se actualiza la capa nueva.

## Qué NO se puede concluir

- Esto prueba la **idea de congelar y apilar**, no 3DSC completo: no hay grafo disperso, estados sinápticos por conexión, crecimiento ni compartimentos dendríticos. Es la fase 2 de la hoja de ruta en su forma más simple (capas completas congeladas).
- La pila usa la **identidad de la tarea** para elegir capas y cabeza. Sin enrutador, es un límite superior; un enrutador aprendido reintroduce parte del olvido.
- Una capa nueva por tarea, lr sin ajustar para la capa nueva, 3000 pasos y 3 semillas. La plasticidad podría mejorar con más capas por tarea, conexiones laterales o más pasos; no se probó.
- Tareas sintéticas y muy distintas entre sí; con tareas más parecidas podría aparecer transferencia.
- Solo Hyena. SSM y TinyGPT no se ejecutaron aquí.

## Siguiente paso razonable

Probar si la pila mejora cuando la capa nueva puede **leer también las salidas intermedias de las capas congeladas** (conexiones laterales, como en Progressive Networks) y con 2 capas por tarea, con el mismo protocolo. Si aun así queda por debajo del replay, la ventaja de la idea sería "no necesitar datos antiguos", no "retener mejor". Solo después tendría sentido la protección parcial tipo PackNet (congelar un porcentaje de conexiones en lugar de capas enteras), que es lo más cercano a las conexiones consolidadas de 3DSC.

## Archivos

`lab/include/drhen/hyena/hyena_stack_lm.hpp` (modelo), `lab/tests/hyena_stack_tests.cpp` (3 pruebas: equivalencia con HyenaLM, gradiente con capas/cabeza parciales, aislamiento de lo inactivo; pasan), `mt/drhen_freeze_stack.cpp` (experimento), `mt/sched_fs.py`, `mt/summ_fs.py`, `mt/run103.sh`, `resultados_crudos/`, `RESULTADOS_tablas_pila_congelada.md`.

Compilar: `g++ -O3 -march=native -std=c++20 -Ilab/include mt/drhen_freeze_stack.cpp -o fs`. La prueba necesita `check.hpp` del laboratorio completo (`-Ilab/tests`). Ejemplo: `./fs --strategy stack --seed 101 --steps 3000 --out salida`.

---

# Ronda 2: congelado parcial por importancia y capa nueva como copia (propuesta del usuario)

**Variantes** (mismo protocolo, 3000 pasos/fase, semillas 101–103; binario `fs2`, código en `mt/drhen_freeze_stack.cpp`):
- **stack_copy**: como stack, pero la capa nueva y su cabeza arrancan como copia de la capa/cabeza anterior en vez de ruido. La capa nueva ya lee lo de abajo (flujo residual).
- **packnet30 / packnet50**: congelado parcial por importancia sobre el modelo de 6 capas. Al terminar cada tarea se conserva la fracción `keep` (30 % / 50 %) de los pesos libres con mayor |peso| en cada matriz de las capas (pasan a ser de esa tarea y quedan congelados), el resto se pone a 0 y queda libre para tareas futuras, y se reajusta lo conservado (20 % de pasos extra). Las normas y sesgos se entrenan solo en la tarea 1. La tarea t se evalúa anulando los pesos que pertenecen a tareas posteriores (**necesita conocer la tarea**, como la pila). Cabezas por tarea. Es el esquema de PackNet con selección por magnitud.

| Configuración | n | Precisión final media | Olvido medio | Congelado verificado |
|---|---|---|---|---|
| plain6 | 3 | 0.286 ± 0.016 | 0.789 | n/a |
| replay6 (idealizado) | 3 | 0.888 ± 0.022 | 0.040 | n/a |
| stack (ronda 1) | 3 | 0.723 ± 0.016 | 0.000 | OK |
| stack_copy | 3 | 0.738 ± 0.013 | 0.000 | OK |
| **packnet30** | 3 | **0.885 ± 0.017** | **0.000** | OK |
| packnet50 | 1 | 0.813 | 0.000 | OK |

packnet30 tras la fase 5 (media de 3 semillas): copy-48 1.000, copy-128 1.000, copia inversa 0.898, asociación 0.565, recuperación 0.962. Parámetros 39 808; ~710 s por semilla.

**Lectura**
1. **El congelado parcial por importancia sí cierra la brecha:** 0.885 frente a 0.723 de la pila completa y 0.888 de replay, con olvido 0 verificado (los pesos propiedad de cada tarea no cambian; las tareas viejas se reproducen exactamente). Con tres semillas, packnet30 y replay son indistinguibles en media (diferencia 0.003, sd ≈ 0.02); no puedo decir que uno sea mejor.
2. **Dejar plasticidad libre importó más que el punto de partida:** la copia como inicio da +0.015 (0.738 vs 0.723), dentro del ruido entre semillas (sd ≈ 0.015). No hay evidencia clara de que copiar ayude en estas tareas.
3. **Conservar menos es mejor aquí:** keep 0.5 (una semilla) queda en 0.813 frente a 0.885 con 0.3; deja menos pesos libres para las tareas finales. No exploré valores menores ni asignación decreciente.
4. **Lo que sigue sin resolverse:** la asociación (0.565) queda igual que con entrenamiento normal (≈0.6); no es un problema de olvido sino de capacidad de aprender esa tarea. Y la ventaja de packnet sobre la pila es a costa de ser un esquema con oráculo de tarea: sin saber qué tarea es, no se sabe qué máscara aplicar.
5. **Relación con 3DSC:** esto corresponde a las "conexiones consolidadas / plásticas / disponibles" de la fase 2, con importancia = |peso|. Un criterio de importancia mejor (utilidad medida, no magnitud) y una política de qué hacer cuando se agota la capacidad libre son los siguientes puntos a probar. Con 5 tareas no se agota; con 30–50 sí se vería.

**Limitaciones adicionales:** keep 0.5 con una sola semilla; no probé importancia distinta de la magnitud, ni más tareas, ni inferir la tarea sin oráculo; replay sigue siendo idealizado (generador sin buffer).

---

# Ronda 3: enrutadores que eligen la máscara sin indicar la tarea

**Base:** packnet30 (misma configuración, semillas 101–103, 3000 pasos/fase; `--route 1` en `mt/drhen_freeze_stack.cpp`, binario `fs3`). El modelo entrenado es idéntico al de la ronda 2 (el oráculo reproduce 0.885). La máscara de la tarea u son los pesos propiedad de las tareas ≤ u más la cabeza u (máscaras anidadas).

**Entrada de los enrutadores:** solo el prompt (tokens hasta el primer token de salida): histograma de símbolos, último token y log(longitud) = 33 características. No usan la etiqueta de tarea ni los objetivos.

| Variante | Qué hace | Memoria |
|---|---|---|
| Oráculo | máscara correcta (límite superior) | — |
| A_seq | MLP 33→24→5 entrenado de forma secuencial, solo con los datos de la tarea actual | 3.8 KB |
| A_buf | igual, pero repasa 32 vectores de características guardados por tarea pasada | 3.8 KB + 4.2 KB/tarea |
| B | prototipos: media y varianza diagonal por tarea; elige la máscara de mayor verosimilitud | 264 B/tarea |
| Aleatorio | máscara uniforme entre las tareas vistas (esperanza exacta) | — |
| *_ruido | A_buf y B con 20 % de los tokens del prompt corrompidos (el modelo recibe la entrada limpia) | — |
C (enrutamiento dinámico) no se implementó.

## Resultados tras la fase 5 (media de 3 semillas; precisión por símbolo del cerebro completo)
| Router | Precisión media 5 tareas | Identificación de la tarea |
|---|---|---|
| Oráculo | 0.885 ± 0.017 | 1.000 |
| A_seq | 0.270 ± 0.015 | 0.200 |
| **A_buf** | **0.885 ± 0.017** | **1.000** |
| **B (prototipos)** | **0.885 ± 0.017** | **1.000** |
| Aleatorio | 0.280 ± 0.008 | 0.188 |
| A_buf con ruido | 0.885 | 1.000 |
| B con ruido | 0.885 | 1.000 |

**Coste de elegir mal la máscara** (precisión de la tarea en fila con la máscara de la columna, modelo final):
| Real \ máscara | copy-48 | copy-128 | inversa | asoc. | recup. |
|---|---|---|---|---|---|
| copy-48 | 1.000 | 0.187 | 0.088 | 0.535 | 0.100 |
| copy-128 | 0.066 | 1.000 | 0.094 | 0.097 | 0.087 |
| copia inversa | 0.110 | 0.106 | 0.898 | 0.113 | 0.105 |
| asociación | 0.322 | 0.150 | 0.133 | 0.565 | 0.098 |
| recuperación | 0.098 | 0.089 | 0.143 | 0.151 | 0.962 |

## Lectura
1. **Tu advertencia queda confirmada con datos.** Un error de enrutamiento no degrada suavemente: casi cualquier máscara equivocada deja la tarea cerca del azar (≈0.1). La única excepción es copy-48 con la máscara de asociación (0.535), probablemente porque comparte pesos de copia por el anidamiento. Medir solo la precisión del enrutador subestimaría el riesgo: cada fallo cuesta casi una tarea entera.
2. **A_seq colapsa por completo:** un clasificador entrenado solo con la tarea actual predice siempre la última (identificación 0.200, rendimiento 0.270 ≈ aleatorio). Es exactamente el temor de construir "otro sistema que olvida": el enrutador supervisado necesita memoria de lo pasado.
3. **Con memoria mínima el problema desaparece en este banco:** A_buf (4.2 KB por tarea de características, sin ejemplos completos) y B (264 bytes por tarea, sin repaso) alcanzan 100 % de identificación y el rendimiento del oráculo, incluso con el 20 % del prompt corrompido. **B consigue lo mismo que A con ≈ 16 veces menos memoria y sin entrenar ni poder olvidar**, así que sería mi opción por defecto.

## Por qué esto NO responde todavía a la pregunta de fondo
- **El banco es demasiado fácil para enrutar.** Cada tarea trae marcadores explícitos en la entrada (token separador propio, y longitudes distintas entre copy-48 y copy-128). Un histograma de tokens basta. Que el enrutador "reconozca la tarea" aquí equivale a leer la instrucción que la entrada ya contiene; no prueba que el cerebro pueda inferir qué conocimiento necesita cuando la entrada no lo dice.
- **No se probó** el caso difícil: tareas con el mismo formato de entrada y reglas distintas, entradas fuera de distribución, mezclas de tareas o tareas nuevas que no corresponden a ninguna máscara (detección de novedad, que B permitiría con un umbral de distancia).
- El enrutador usa características de entrada fijas, no la representación interna del cerebro.
- Un solo hiperparámetro de cada router, sin ajustar; 3 semillas; Hyena únicamente.
- C (enrutamiento dinámico, activar varios grupos) y los grupos funcionales compartidos (consolidado / reutilizado / plástico / en evaluación) no se implementaron. Un paso previo útil: medir por ablación qué pesos usan realmente varias tareas.

## Siguiente paso propuesto
Construir un banco de enrutamiento difícil antes de seguir sumando mecanismos: (a) tareas con el mismo separador y entradas similares, donde la distinción esté solo en el contenido o en ejemplos previos; (b) entradas sin marcador de tarea; (c) una tarea desconocida, para medir si B rechaza en lugar de elegir una máscara equivocada. Con ese banco, comparar A_buf, B y un enrutador que use la representación interna del cerebro.

---

# Ronda 4: banco de enrutamiento difícil (A, B, D, oráculo, aleatorio)

**Condiciones respetadas:** mismos pesos PackNet30 y mismas semillas 101–103 (se regeneraron con `--save`; el resultado coincide con la ronda 2), **sin reentrenar el cerebro**; construcción / validación / prueba con muestras distintas; umbrales de rechazo calibrados solo en validación y con tareas conocidas (aceptar 99 % de las conocidas); memoria y latencia registradas; matriz de máscara equivocada y ablación incluidas.

**Qué cambia respecto a la ronda 3.** El cerebro siempre recibe la entrada original; el enrutador recibe una *vista* de ella:
- `orig` (control); `neutral` (todos los marcadores 11–15 pasan al mismo token: copy-48 y copia inversa quedan con vistas idénticas, es decir, **ambiguas por construcción**); `sin_marcador` (se eliminan); `corrupta 20/40/60 %` (tokens sustituidos al azar, también el marcador).
- Tareas **desconocidas** que nunca participaron en construcción: `desc_nuevo` (marcador 0 jamás visto) y `desc_ruido` (símbolos aleatorios sin estructura).
- D usa el flujo residual de Hyena (media sobre posiciones + último estado, 64 dimensiones) bajo la máscara 0, que está congelada, así que no cambia con las fases. Es un clasificador de prototipos sobre esas características, de modo que B y D solo difieren en las características.
- `B_aug` (exploratorio, no pedido): B con prototipos ajustados sobre una mezcla de vistas, para ver si así detecta ambigüedad.

## Resultados (3 semillas; ver `RESULTADOS_banco_enrutamiento.md` para todas las vistas)
"Cerebro completo" = exactitud por símbolo sobre las 5 tareas ponderada por número de símbolos, contando la abstención como 0. No es el mismo promedio simple de las rondas anteriores (la asociación pesa la mitad), por eso el oráculo marca 0.921 y no 0.885.

| Vista | Router | Identificación | Máscara equivocada | Rechazo desconocida nueva | Rechazo desconocida ruido | Cerebro completo |
|---|---|---|---|---|---|---|
| orig | Oráculo | 1.000 | 0.000 | — | — | 0.921 |
| orig | A (buffer) | 0.987 | 0.004 | 0.67 ± 0.57 | 0.02 | 0.913 |
| orig | **B** | 0.978 | 0.000 | **1.00** | 0.05 | 0.904 |
| orig | D (interna) | 0.855 | 0.121 | 0.05 | 0.07 | 0.841 |
| orig | Aleatorio | 0.187 | 0.813 | 0.00 | 0.00 | 0.283 |
| neutral | A | 0.653 | 0.341 | | | 0.542 |
| neutral | B | 0.643 | 0.333 | | | 0.532 |
| neutral | **D** | **0.734** | 0.232 | | | **0.619** |
| sin_marcador | A | 0.342 | 0.622 | | | 0.264 |
| sin_marcador | B | 0.309 | 0.269 (42 % abstiene) | | | 0.215 |
| sin_marcador | **D** | **0.652** | 0.281 | | | **0.500** |
| corrupta 40 % | A / B / D | 0.678 / 0.671 / 0.703 | 0.306 / 0.208 / 0.263 | | | 0.655 / 0.631 / 0.720 |

## Lectura
1. **Con marcadores intactos, B y A bastan** (≈ 98 % de identificación, ≈ 0.91 frente a 0.92 del oráculo). D, que usa la representación interna, es peor aquí (0.855): la representación interna de la máscara 0 mezcla más cosas y confunde tareas parecidas.
2. **Cuando los marcadores desaparecen, B y A se desploman y D aguanta mejor** (sin marcador: D 0.50 frente a A 0.26 y B 0.22 de rendimiento completo; D identifica 65 % frente a 31–34 %). Es el patrón "B falla, D funciona" de tu tabla, con una salvedad: el fallo de B se debe en parte al diseño de sus características (la longitud del prompt cambia al borrar un token y la varianza mínima es muy pequeña, así que B se vuelve frágil y se abstiene el 42 % de las veces). No concluyo que las características superficiales no puedan arreglarse; solo que estas no resisten.
3. **Ninguno detecta la ambigüedad.** En la vista neutral, copy-48 y copia inversa son indistinguibles por construcción, y los tres routers eligen una máscara el 94–97 % de las veces (abstención correcta 2–7 %), fallando la mitad de ellas. El router ve una entrada que coincide exactamente con un prototipo conocido y no tiene forma de saber que otra tarea compartiría esa misma vista. Confirmas el punto de ChatGPT: es insuficiencia de información, y exige un mecanismo explícito de abstención que modele el solapamiento entre tareas. `B_aug` (prototipos con vistas aumentadas) **no lo resolvió** (abstención correcta 6.5 %).
4. **Rechazo de tareas desconocidas: depende del tipo.** B rechaza el 100 % de las entradas con un marcador nunca visto, A es errático entre semillas (0.67 ± 0.57), D casi no rechaza (0.05). Pero **todos aceptan el ruido sin estructura** (rechazo 2–7 %): sus prompts se parecen estadísticamente a los de las tareas conocidas en estas características, así que se enrutan a alguna máscara. Es decir, el rechazo funciona solo cuando lo desconocido es visiblemente nuevo en las características; no hay detección de novedad real.
5. **Corrupción:** hasta el 20 % los tres degradan poco (0.78–0.80 contra 0.92); con 40–60 %, D conserva más rendimiento (0.72 y 0.67) que A y B (0.66/0.63 y 0.53/0.50). Falsos rechazos de B suben hasta 17 % con el 60 %.
6. **Coste de elegir mal sigue siendo catastrófico:** una máscara equivocada deja la tarea en ≈ 0.1 (salvo copy-48 con la máscara de asociación, 0.53). Por eso la tasa de máscaras equivocadas pesa más que la de identificación.
7. **Costes:** B 264 bytes/tarea; D 512 bytes/tarea (más 512 bytes de estandarización); A 4.2 KB/tarea de buffer + 3.8 KB del MLP. La extracción de características superficiales cuesta ≈ 0.1 µs por prompt. D requiere una pasada del cerebro por prompt (≈ 650 µs en una CPU compartida, del orden de una pasada completa, ≈ 480 µs por secuencia); es decir, D multiplica por ≈ 2 el coste de inferencia en esta implementación. Las latencias son orden de magnitud, no medidas limpias.
8. **Ablación de pesos compartidos: no concluyente.** Anular los pesos propiedad de la tarea k dentro de la máscara de t>k destruye la precisión de t (a ≈ 0.1), pero anular el mismo número de pesos al azar de esa máscara también (caídas 0.84–0.91 frente a 0.80–0.87). Con ~35 % de los pesos eliminados, la red entera se rompe y la prueba no discrimina entre dependencia específica y daño general. Hace falta una ablación más fina (porcentajes pequeños, por capa o por importancia). No puedo decir, con esto, cuántos pesos protegidos son utilizados funcionalmente por varias tareas.

## Respuesta a tu tabla de interpretación
- **B sigue igualando al oráculo:** sí con marcadores; no sin ellos.
- **B falla, D funciona:** parcialmente: ocurre sin marcadores y con ruido alto; no con marcadores claros ni en rechazo.
- **A funciona y B falla:** no se observó.
- **Todos fallan en entradas ambiguas:** sí, y no abstienen. Esto exige contexto adicional o un mecanismo de abstención que modele el solapamiento entre tareas.

## Limitaciones
- 3 semillas y un solo conjunto de tareas sintéticas; los intervalos son desviaciones entre semillas, no pruebas estadísticas.
- Las "vistas" alteran solo lo que ve el enrutador; el cerebro sigue recibiendo marcadores. Es una prueba de la información disponible para enrutar, no de un sistema sin instrucciones.
- Las desconocidas son solo dos y de tipo sintético; no hay tareas desconocidas con vocabulario y formato idénticos a los conocidos.
- Los umbrales (1 % de falsa abstención) y los pisos de varianza (B 1e-3, D 1e-2) son una elección única, no explorada. D usa solo la máscara 0 y un único tipo de característica (media + último estado).
- Latencias con CPU compartida.

## Siguiente paso sugerido
Antes de C o de los grupos funcionales: (1) un mecanismo de abstención por solapamiento (prototipos con distancias entre tareas y una regla de margen calibrada con vistas degradadas de tareas conocidas), (2) una detección de novedad que mire estructura (por ejemplo, distribución de posiciones o consistencia interna), no solo histogramas, (3) una ablación más fina para estimar el uso compartido de pesos, y (4) un banco donde las tareas distintas compartan formato y vocabulario y la diferencia esté en el contexto previo (ejemplos) y no en un marcador.
