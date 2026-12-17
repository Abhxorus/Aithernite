# Experimento A — Aprendizaje por derivación de configuraciones (3DSC)

**Estado:** ejecutado (3 semillas: 101, 102, 103). Los resultados medidos, las interpretaciones y las hipótesis están en secciones separadas. Nada de lo que sigue se ha estimado: todo número de las secciones 4–7 sale de `mt/dvrun/` (datos crudos por semilla incluidos en el zip).
**Alcance cumplido:** copia independiente (`mt/drhen_derive.cpp`, copia de `drhen_freeze_stack.cpp`); no se modificó Aithernite/DRHEN, Hyena, SSM, H-A-H-A-H, DRHEN Lab ni resultados/checkpoints previos; sin enrutamiento, novedad, abstención, replay ni memoria externa; misma arquitectura (Hyena, 6 capas, d=32, 5 cabezas, 39 808 parámetros), mismos parámetros iniciales por semilla, mismo optimizador, `lr`, lote (16) y 3000 pasos por fase para todos los métodos.

## 0. Inspección previa (lo que encontré antes de implementar)

- **Cómo se entrenó PackNet30:** AdamW reiniciado por fase, `lr` 3e-3 con calentamiento y coseno, lote 16, 3000 pasos por fase. En cada tarea se entrenan los pesos libres de las matrices de las capas; al terminar se conserva el 30 % de los pesos libres de mayor |w| (propiedad de la tarea, congelados), el resto se pone a 0 y queda libre, y se reajustan los conservados 600 pasos más (20 %). Las normalizaciones, sesgos y el *skip* de las capas se entrenan solo en la tarea 1 y quedan fijos; cada tarea tiene su cabeza. La tarea t se evalúa anulando los pesos que pertenecen a tareas posteriores. Todo esto es el código original, sin cambios.
- **Evaluación:** precisión por símbolo en 200 secuencias nuevas, con semilla fija por tarea (`semilla×31+1000+tarea`). Se usa idéntica en todos los métodos.
- **¿Aísla copy-48 → copy-128 la derivación?** Sí. Resultados previos con entrenamiento convencional: tras aprender copy-128, copy-48 cae de 1,00 a 0,25 (cabeza única) o 0,08 (cabeza por tarea); PackNet30 mantiene 1,00. No hubo que cambiar el banco. **Salvedad:** ambas tareas son la misma operación con distinta distancia, así que cabe esperar *transferencia* positiva hacia copy-128 y no es una prueba de especialización entre tareas distintas.

## 1. Diseño matemático del mecanismo de derivación

Notación: `Θ0 ∈ ℝ^N` (N = 39 808) son los parámetros de Z0 tras aprender T1. `𝒞 ⊂ [N]` son los parámetros candidatos a especializarse: las matrices de las capas (`W_in, W_out, filtros, short_w`), |𝒞| = 34 848, la misma población que PackNet poda. Las normalizaciones, sesgos y *skip* de las capas **no** son candidatos (igual que en PackNet).

**Configuración derivada.** `Z1 = (S, v, E, u)` con
- `S ⊂ 𝒞`, |S| = K: pesos que Z1 modifica (presupuesto);
- `v ∈ ℝ^K`: valores propios de esos pesos; `v = Θ0[S]` al nacer (copy-on-write);
- `E`: parámetros exclusivos de T2 que no existen en Z0 (cabeza 1, normalización final 1, filas de embedding de símbolos que aparecen por primera vez en T2); `u` sus valores. Son los mismos que PackNet asigna a la tarea 2.

Materialización: `Θ1[i] = v_i` si `i ∈ S`; `u_i` si `i ∈ E`; `Θ0[i]` en otro caso.
Almacenamiento: `Θ0` (una vez, compartido) + parche `{(i, valor) : i ∈ S ∪ E}`, de `8(K+|E|)` bytes.

**Aprendizaje de T2.** `min_{v,u} 𝓛_T2(f(x; Θ1(v,u)))`. Los gradientes de los parámetros fuera de `S ∪ E` se anulan y sus valores se restauran a `Θ0` tras cada paso (como hace PackNet con lo congelado); `Θ0` vive en un almacén distinto del buffer de trabajo y **nunca se escribe**.

**Asignación de capacidad (elección inicial).** Sensibilidad de primer orden: `s_i = 𝔼_b |∂𝓛_T2/∂θ_i|` medida en Z0, después de calentar la cabeza nueva (300 pasos con Z0 congelado, para que el gradiente no refleje una cabeza aleatoria), promediada en 50 lotes sin actualizar; `S` = los K parámetros candidatos con mayor `s_i` (global, sin cuota por capa). Justificación: depende de la tarea nueva y no del tamaño del peso, así que no presupone que importan los de mayor magnitud. **Limitaciones:** es una señal local de primer orden en un solo punto (ignora curvatura y cómo cambia el gradiente al entrenar), el top-K global puede concentrar el presupuesto en pocas matrices, y no mide el efecto sobre T1 (el riesgo de interferencia no entra en la selección).
**Alternativas conservadas, no implementadas:** sensibilidad de la pérdida ante perturbación, importancia funcional (Fisher), cuota por capa, selección iterativa durante el entrenamiento.

**Presupuesto.** K principal = 7 320 = lo que PackNet30 asigna a la tarea 2 (30 % de 24 372 pesos libres). **No es equivalente:** Z1 hereda los 39 808 valores de Z0 (PackNet T2 lee 10 476 + 4 960 y posee 7 320); y Z0 es la red densa entrenada, no la podada. Se incluyen K = 1 500 (presupuesto menor) y dos controles con el mismo K = 7 320: selección **aleatoria** y selección **por magnitud** (la hipótesis que el enunciado pide no asumir).
**Pasos de entrenamiento:** para igualar condiciones, la derivación usa 300 pasos de calentamiento de cabeza + 2 700 pasos de entrenamiento de los pesos seleccionados = 3 000 optimizador-pasos, más 50 lotes de sensibilidad sin actualización (coste extra medido y reportado).

## 2. Algoritmo

1. Entrenar T1 (copy-48), 3000 pasos, todos los parámetros → `Z0 = Θ0` (idéntico al primer paso de M1; se verifica).
2. Guardar Θ0 en un almacén separado (memoria y `Z0.bin`); calcular su hash FNV-1a y una copia para comparación exacta.
3. Calentar cabeza/normalización 1/embeddings nuevos 300 pasos con todo lo demás en Θ0.
4. Calcular `s_i` en 50 lotes; elegir `S` (grad, mag o aleatoria).
5. Entrenar 2 700 pasos solo `S ∪ E`.
6. Guardar el parche (índices uint32 + valores float32) en disco.
7. Ejecutar las 7 pruebas de integridad y las evaluaciones.

## 3. Cambios realizados en la copia experimental

- `drhen_derive.cpp` = copia de `drhen_freeze_stack.cpp`. Las estrategias `plain` y `packnet` son el código original sin cambios (se invocan con `--phases 2`; plain con `--task-heads 1`, para igualar cabezas).
- Añadido: `--strategy derive` (con `--variants`, `--head-warm`, `--probe-batches`), captura del snapshot de Z0, `metrics_extra.csv` (RAM, disco, inferencia) para plain y PackNet, las 7 pruebas de integridad y el CSV de derivación.
- **Condición «copia completa de Z0»:** M1 con Z0 conservado aparte es *exactamente* la misma computación de T2 que M1 (mismo Z0, mismos lotes, todos los parámetros libres), así que su precisión en T2 es la de M1 y Z0 queda intacta por ser otra copia; no se reentrenó. Su coste es 39 808 parámetros exclusivos (100 %).
