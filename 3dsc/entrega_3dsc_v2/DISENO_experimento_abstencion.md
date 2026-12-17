# Enrutamiento — Diseño del experimento de abstención (Parte I)

**Estado:** diseño para revisión. No se ha implementado ni ejecutado nada de lo descrito aquí. No hay resultados nuevos en este documento.
**Base:** pesos PackNet30 ya guardados (`mt/models/s101..s103`), las mismas semillas, sin reentrenar el cerebro. El banco nuevo será un programa **nuevo** (`drhen_route_bench2.cpp`, salidas en `rbrun2/`); `drhen_route_bench.cpp` y `rbrun/` no se tocan.
**Informe de resultados:** separado y posterior (no existe todavía).

---

## 1. Evidencia previa que condiciona el diseño (resultados reales de la ronda 4)

Cerebro completo, precisión ponderada por símbolo, abstención = 0, oráculo 0,921; 3 semillas.

| Vista | A buffer | B prototipos | D interno | Observación |
|---|---|---|---|---|
| original | 0,913 | 0,904 | 0,841 | los tres cerca del oráculo |
| neutra | 0,542 | 0,532 | 0,619 | ver corrección abajo |
| sin_marcador | 0,264 | 0,215 | 0,500 | B rechaza falsamente 42 % |
| corrupta40 | 0,655 | 0,631 | 0,720 | |

- Rechazo de entradas desconocidas (vista original): B rechaza el 100 % del marcador nuevo; A 0,67±0,57; D 0,05. **Todos aceptan ruido** (rechazo 2–7 %).
- Abstención correcta en ambigüedad (`sin_marcador`): 2–13 %.
- Una distancia pequeña al prototipo **no** garantiza entrada conocida: el ruido queda «cerca» de algún prototipo y es aceptado.

**Corrección a mi interpretación anterior.** Presenté la vista «neutra» como un caso de ambigüedad. No lo es: la versión neutra de un prompt *reverse* es **exactamente un prompt válido de copy-48** (mismo formato, solo cambia el marcador). Es **aliasing**: la información que distingue las tareas no está en la entrada, ningún enrutador que mire solo el prompt puede resolverlo y no es un fallo del router. El caso de ambigüedad real es `sin_marcador` (marcador borrado: la entrada es compatible con varias tareas), y ahí los enrutadores casi no se abstienen (A 1 %, B 7 %, D 3 %). Además, parte de la debilidad de B ahí es de diseño de rasgos (desplazamiento de longitud, piso de varianza muy pequeño), no del enfoque en sí.

---

## 2. Taxonomía y verdad de referencia (se fija antes de ver resultados)

| Clase | Definición operativa | Acción correcta |
|---|---|---|
| **K** conocida clara | prompt original válido de una tarea conocida | aceptar y enrutar a su tarea |
| **AMB** ambigua | entrada obtenida de prompts de tareas conocidas borrando la información que las distingue (marcador eliminado/anulado); el conjunto `A(x)` = tareas cuyo prompt válido puede producir `x` tiene `\|A(x)\|≥2` | abstenerse o devolver el conjunto `A(x)` |
| **ALIAS** engañosa | `x` es un prompt válido de otra tarea (vista neutra) | **sin acción esperada**; se reporta como control, no se puntúa como fallo |
| **UNK** desconocida | no pertenece a ninguna tarea conocida (subtipos abajo) | rechazar («no hay configuración adecuada») |
| **DEG** degradada | prompt conocido con corrupción/truncado/ruido | decidir si es decidible; ver regla abajo |

**Subtipos UNK (se separan siempre en los resultados):**
- `unk_marcador`: marcador nuevo no visto (uno distinto en calibración y en prueba).
- `unk_estructura`: **marcador conocido con estructura nueva** (longitudes fuera de rango, nº de pares distinto en asociación, marcadores intercambiados). Es el caso más difícil: lo reconoce el marcador, lo delata la estructura.
- `unk_ruido`: secuencias aleatorias con longitudes de tareas conocidas.
- `unk_token`: inserción del token 0 (nunca usado) en entradas conocidas.

**Regla para DEG (fijada de antemano):** cuadrícula de severidades (sustitución aleatoria de tokens 10/20/40/60/80 %, truncado de cola 10–50 %, anulación a token 0 de 10–50 %). Una severidad cuenta como «debe abstenerse» si la precisión del **cerebro con la máscara correcta (oráculo)** en el conjunto de *validación* cae por debajo del 50 % de su precisión limpia. Por debajo de ese punto se reporta riesgo–cobertura, no abstención correcta. Esto evita decidir a posteriori qué es «demasiado degradado».

---

## 3. Señales

Todas se calculan sin entrenar un clasificador de rechazo (se evita «otro sistema que aprende y recuerda»): solo **umbrales escalares**.

| Señal | Definición | Aplica a |
|---|---|---|
| `d1` | distancia al prototipo más cercano (Mahalanobis diagonal; en D, sobre estado interno estandarizado) | B, D |
| `m` | margen `d2 − d1` entre los dos prototipos más cercanos (en A: diferencia de probabilidad top-2 del MLP) | A, B, D |
| `s` | **estabilidad** ante `K` perturbaciones (descarte de tokens p=0,1; permutación local; truncado de cola 10 %): fracción de acuerdo con la decisión sin perturbar y dispersión media de la representación | A, B, D |
| `n` | **novedad estructural**: rasgos calculados solo del conjunto de construcción (longitud, nº de marcadores y posición, entropía del histograma de símbolos, presencia del token 0, repeticiones); puntuación = distancia de Mahalanobis a la distribución de cada tarea conocida, tomando el mínimo | todos (rasgos del prompt, sin red) |

Los rasgos de `n` se definen **solo con los datos de construcción**; los tipos UNK de prueba no se usan para elegirlos (sin fuga).

**Política (tres umbrales y un orden fijo):**
1. `n > τ_n` → **DESCONOCIDA**
2. si no, `s < τ_s` → **DEGRADADA**
3. si no, `m < τ_m` → **AMBIGUA** (devuelve el top-2 como candidatos)
4. si no, `d1 > τ_d` → **DESCONOCIDA**
5. si no → **ACEPTAR** tarea `argmin d`

Se ablacionan: cada señal sola, cada par y la política completa, para saber qué aporta cada una. Orden alternativo del paso 1–4 como control de sensibilidad.

---

## 4. Calibración (solo validación)

Tres conjuntos de datos disjuntos, con semillas de flujo documentadas y distintas:
- **construcción**: prototipos / buffer / estadísticas de `n` (ya separado en el banco actual);
- **validación**: todos los umbrales;
- **prueba**: números reportados.

Protocolo:
1. `τ_d`, `τ_n`: se fijan para que el rechazo falso de K en validación sea ≤ 5 % (cuantil sobre K limpia).
2. `τ_s`, `τ_m`: se eligen en validación sobre una **familia de calibración** (anulación a token 0 + `unk_marcador` A); se evalúan en **familias reservadas** (marcador borrado, truncado, sustitución, `unk_marcador` B, `unk_estructura`, `unk_ruido`, `unk_token`). Así se mide si los umbrales generalizan en vez de ajustarse al banco.
3. Umbrales por tarea vs globales: ambos, porque con 5 tareas hay 5 «modos» y un umbral global puede ser demasiado holgado o estricto.
4. Todo umbral queda registrado con su semilla y valor en `meta.csv`.

Control de fuga: ningún UNK de prueba entra en construcción ni en validación; la familia de calibración se declara antes de ejecutar.

---

## 5. Bancos de prueba

K, AMB (`sin_marcador` con y sin cambio de longitud para separar el rasgo de longitud), ALIAS (neutra), UNK ×4 subtipos, DEG (cuadrícula). Tamaño: mínimo 200 prompts por tarea y celda y por semilla (se ajustará al banco existente para ser comparable). Las 3 semillas 101–103 son tres modelos PackNet30 distintos; se reportan por semilla y la media.

Enrutadores: A (buffer), B (prototipos), D (representación interna), oráculo, aleatorio. Oráculo en abstención = conoce la categoría verdadera (cota superior). Aleatorio = tarea aleatoria + abstención aleatoria **con la misma cobertura que la política evaluada** (control de cobertura igualada).
Controles triviales: «nunca abstenerse» y «siempre abstenerse» (el primero da el techo de cobertura; el segundo evita que una abstención alta parezca mérito).

---

## 6. Métricas

Separadas en tablas independientes para **ambigüedad** y **novedad** (como pides).

**Nivel enrutador**
- Precisión de enrutamiento: sobre aceptadas (selectiva) y cobertura sobre K.
- Matriz de confusión 5 × (5 + abstención) para K y para cada categoría.
- **Abstención correcta** = P(abstención | AMB/UNK/DEG-debe) por subtipo.
- **Rechazo incorrecto** = P(abstención | K) y por severidad.
- **Aceptación de desconocidas** = P(aceptar | UNK) por subtipo.
- Matriz de máscara equivocada (como en la ronda 4) para los errores aceptados.
- Entre las abstenciones: causa asignada (ambigua/desconocida/degradada) vs causa real (secundaria).

**Nivel cerebro completo**
- Precisión ponderada por símbolo con abstención = 0 (comparable con 0,921).
- Curva riesgo–cobertura y área bajo ella (AURC).

**Costes**
- Memoria auxiliar (B 264 B/tarea; D 512 B/tarea + 512 B de estandarización; A 4,2 KB/tarea + 3,8 KB MLP, ya medidas) más la de `n` y `s`.
- Latencia (µs/prompt, mediana de repeticiones; ruido de CPU declarado) y operaciones adicionales contadas analíticamente. `s` con D cuesta `K` pasadas de la red: se reporta.

**Estadística:** Wilson para proporciones; McNemar exacto para comparaciones pareadas sobre las mismas entradas; bootstrap sobre prompts dentro de semilla. No se promedian semillas sin mostrar la dispersión.

---

## 7. Criterios de decisión propuestos (para fijar antes de ejecutar; ajustables por ti)

La política se considera útil si, en las 3 semillas:
1. rechazo incorrecto en K ≤ 5 %;
2. la aceptación de `unk_ruido`, `unk_token` y `unk_estructura` baja claramente respecto a la regla «solo distancia» (propuesta: ≥ 30 puntos absolutos, con intervalos de Wilson no solapados);
3. la abstención en AMB supera la del control de cobertura igualada;
4. la precisión del cerebro con abstención = 0 no cae respecto a la ronda 4 en K más de 2 puntos.
D se justifica solo si su mejora en AMB/DEG compensa un coste ≈2× de inferencia; se reporta como compromiso, no como victoria.

---

## 8. Riesgos y límites esperados

- **Aliasing no resoluble:** ALIAS no se puntúa; se documenta.
- **`unk_estructura`** puede seguir aceptándose: depende de que `n` capture la diferencia; es posible que ningún rasgo barato la separe.
- **Pocas tareas:** 5 modos hacen inestable la estimación de umbrales por tarea.
- **Atajos:** la longitud y el marcador son rasgos baratos que pueden hacer parecer «buena» una señal; el control `sin_marcador` con longitud igualada los separa.
- **Perturbaciones del propio enrutador:** `s` puede ser inestable por diseño de las perturbaciones, no por la entrada; se ablaciona su magnitud.
- **Un solo tipo de tarea:** conclusiones válidas para este banco de 5 tareas sintéticas; no extrapolar a lenguaje natural.

## 9. Relación con la dimensión de memoria

`DECIDE` del documento matemático usa exactamente estas salidas: ACEPTAR → configuración `z`; AMBIGUA → conjunto candidato (base de una combinación futura, **no se implementa**); DESCONOCIDA → ninguna configuración adecuada. Este experimento no depende de la aprobación de la formulación de memoria y no implementa el enrutador dinámico C ni grupos funcionales.

## 10. Plan de ejecución tras tu aprobación

1. Copiar `drhen_route_bench.cpp` → `drhen_route_bench2.cpp` (el original intacto).
2. Generar bancos nuevos y semillas de flujo documentadas.
3. Implementar señales `d1, m, s, n` y política; ablaciones.
4. Ejecutar 3 semillas, guardar CSV por entrada, umbrales, `meta.csv`.
5. Informe de resultados **separado** (ambigüedad / novedad en tablas distintas), sin estimaciones sustitutivas.

---

## 11. Anexo (13-dic): desviaciones entre este diseño y lo ejecutado

Ejecutado; resultados en `RESULTADOS_abstencion.md`. Desviaciones que conviene conocer:
1. **Estabilidad:** se implementó solo el acuerdo de decisión entre `K=6` perturbaciones; **no** se implementó la dispersión de la representación mencionada en §3.
2. **AMB refinada:** como `|A(x)|≥2` solo ocurre en copy-48 y copia-inversa cuando se pierde el marcador, esas dos tareas forman el banco ambiguo; copy-128, asociación y recuperación con marcador perdido se tratan como «identificables» (deben enrutarse).
3. **Calibración:** si ningún par de umbrales cumplía rechazo ≤ 5 % en validación se usó un valor de reserva y quedó registrado (`AVISO_sin_umbral…` en `meta2.csv`).
4. **Iteración 2 (post hoc):** las perturbaciones de la iteración 1 borraban el marcador y dos subtipos de `unk_estructura` eran prompts válidos de otras tareas (aliasing); se corrigieron después de ver la iteración 1 y se declara como no preregistrado.
5. **Control de «siempre abstenerse»:** no se ejecutó (su resultado es trivial); sí «nunca abstenerse» (política `ninguna`) y azar con cobertura igualada.
6. **Riesgo–cobertura / AURC:** no se calculó; se reportan cobertura y precisión por política y por señal.
