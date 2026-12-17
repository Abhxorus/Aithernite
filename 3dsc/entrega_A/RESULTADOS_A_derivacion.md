# Experimento A — Aprendizaje por derivación de configuraciones (3DSC)

**Estado:** ejecutado con **2 semillas (101 y 102)**, como pediste; los métodos 1 y 2 reutilizan datos de las corridas anteriores. No se avanzó a B ni C.
Código: `mt/drhen_derive.cpp` (programa nuevo e independiente; no se modificó `drhen_freeze_stack.cpp`, Hyena, SSM, H-A-H-A-H ni DRHEN Lab). Datos crudos: `mt/derrun/` (corrida principal), `mt/dersweep/` (barrido de presupuesto), `mt/fsrun/` (datos previos reutilizados). Agregación: `summ_der.py`, `summ_der_sweep.py`.
Las secciones se rotulan **[MEDIDO]**, **[INTERPRETACIÓN]** e **[HIPÓTESIS]**.

## 1. Diseño matemático del mecanismo de derivación

- Red base con `n = 39 808` parámetros (Hyena, 6 capas, d=32, 5 cabezas). `P` = conjunto de parámetros de matriz «podables» (`|P| = 34 848`); normalizaciones, sesgos y skip no se modifican en T2 (igual que PackNet30); `H` = cabeza propia de la tarea (544 parámetros: `W_head.1`, `norm_f.1`).
- **Z0** ∈ ℝⁿ: red entrenada en T1 (3000 pasos, lote 16, AdamW, lr 3e-3; protocolo de la fase 1 de las corridas existentes). Se conserva como snapshot inmutable (hash FNV-1a 64 bits + copia en disco).
- **Z1 derivada de Z0** con un conjunto `S ⊂ P`, `|S| = K`: `Z1[i] = Z0[i]` para `i ∉ S ∪ H` (compartido, no se almacena) y `Z1[i] = θ_i` para `i ∈ S ∪ H` (exclusivo, copy-on-write). La cabeza 1 arranca como copia de la cabeza 0 (se declara como parte de «partir de Z0»).
- **Entrenamiento de Z1:** AdamW sobre T2 (copy-128), 3000 pasos, mismos datos y semillas que los demás métodos; solo se actualizan los índices de `S ∪ H`; los demás se restauran bit a bit a Z0 tras cada paso. Z0 vive en un vector aparte que nunca se pasa al optimizador.
- **Almacenamiento de Z1:** lista `Δ = {(i, θ_i) : Z1[i] ≠ Z0[i]}` (4 B índice + 4 B valor). Reconstrucción: copiar Z0 y aplicar `Δ`; cambio Z0 ↔ Z1: escribir solo los índices de `Δ`.
- **Asignación de capacidad (mecanismo inicial elegido):** *sensibilidad de la pérdida*. Puntuación `s_i = (1/64) Σ_b (∂L_T2/∂w_i)²` sobre 64 lotes de T2 evaluados en Z0 con la cabeza copiada (gradiente cuadrático medio, Fisher empírica de T2 en Z0), y `S` = los `K` mejores de `P` (global, sin cuota por capa). Justificación: es la señal del propio aprendizaje de T2 más barata de obtener y no depende de la magnitud. Limitaciones: se calcula una vez en el punto inicial (puede cambiar durante el entrenamiento), es una medida local, no mide cuánto depende T1 de cada peso.
- **Controles (no son mecanismos alternativos a investigar, sirven para evaluar si la asignación importa):** `rand` (K al azar, cuota proporcional por región), `mag` (mayores |w| por región, como PackNet; el diseño pedía no asumir que basta con la magnitud), `anti` (K de **menor** sensibilidad; control negativo), `cabeza` (K = 0, solo cabeza propia), `full` (copia completa de Z0: todos los parámetros entrenables, Z0 conservada).
- **Presupuesto:** K = 7 320, igual al número de pesos que PackNet30 asignó a T2 (leído del `alloc.bin` guardado). Los controles por región usan ⌈K/|P|·tamaño⌉ y quedan en 7 344 (+24); se informa. Barrido adicional: K ≈ 366 y 1 464 (1 % y 4 % de `P`).
- **Alternativas conservadas como líneas futuras (no implementadas):** magnitud del gradiente acumulada durante el entrenamiento, sensibilidad a perturbaciones, importancia funcional con exclusión de lo que T1 necesita (Fisher de T1), cuota por capa.

## 2. Descripción del algoritmo

1. Entrenar Z0 en T1; guardar snapshot, hash y evaluar (T1 y T2 con la cabeza 0).
2. Calcular `s_i` en Z0 y construir `S`.
3. `Z1 ← Z0`, cabeza 1 ← cabeza 0; entrenar T2 actualizando solo `S ∪ H`.
4. Extraer `Δ`, serializar, reconstruir desde `Z0.bin + Δ` y comparar bit a bit; reevaluar.
5. Comprobar integridad (§7) y medir costes.

## 3. Cambios realizados en la copia experimental

Solo se añadió `mt/drhen_derive.cpp`, que copia las rutinas de datos, evaluación y calendario de aprendizaje de `drhen_freeze_stack.cpp` sin modificarlo. Se reutilizan sin cambios los resultados de `fsrun/plain6_heads_s10x`, `fsrun/plain6_s10x` y `fsrun/packnet30_s10x` (fases 1 y 2).
**Salvedad de reproducibilidad:** mi reentrenamiento de Z0 es reproducible entre mis propias ejecuciones (mismos T1/T2 en la corrida principal y en el barrido), pero **no es idéntico bit a bit** al de las corridas anteriores (p. ej. T2 con cabeza sin entrenar: 0,0950 y 0,0925 frente a 0,0956 y 0,12 antes), así que M1 y M2 son entrenamientos separados con el mismo protocolo y semillas, no la misma red.

## 4. Resultados completos por semilla [MEDIDO]

### A-1. Resultados por semilla (precisión por símbolo, 200 secuencias por evaluación)

| semilla | método | T1 tras aprender T2 | T2 | parámetros que pueden cambiar en T2 | parámetros exclusivos de la 2.ª configuración | tiempo de entrenamiento T2 (s) |
|---|---|---|---|---|---|---|
| 101 | Z0 (solo T1) | 1.000 | 0.164 (cabeza 0) | – | – | – |
| 101 | M1 entrenamiento convencional (cabezas por tarea) (datos previos) | 0.079 | 1.000 | 39,808 | 39 808 (todos) | 260 |
| 101 | M1b convencional (cabeza única) (datos previos) | 0.248 | 1.000 | 37,632 | 37 632 (todos) | 287 |
| 101 | M2 PackNet30 (datos previos) | 1.000 | 1.000 | 24,916 | 7 320 pesos + cabeza | 313 |
| 101 | M3 derivación 3DSC: cabeza | 1.000 | 0.429 | K=0 | 544 | 611 |
| 101 | M3 derivación 3DSC: grad | 0.437 | 1.000 | K=7320 | 7,864 | 636 |
| 101 | M3 derivación 3DSC: mag | 0.701 | 1.000 | K=7344 | 7,888 | 636 |
| 101 | M3 derivación 3DSC: rand | 0.568 | 1.000 | K=7344 | 7,888 | 640 |
| 101 | M3 derivación 3DSC: anti | 0.527 | 1.000 | K=7320 | 7,864 | 632 |
| 101 | M3 derivación 3DSC: full | 0.165 | 1.000 | K=0 | 39,520 | 626 |
| 102 | Z0 (solo T1) | 1.000 | 0.000 (cabeza 0) | – | – | – |
| 102 | M1 entrenamiento convencional (cabezas por tarea) (datos previos) | 0.142 | 1.000 | 39,808 | 39 808 (todos) | 241 |
| 102 | M1b convencional (cabeza única) (datos previos) | 0.068 | 1.000 | 37,632 | 37 632 (todos) | 256 |
| 102 | M2 PackNet30 (datos previos) | 1.000 | 1.000 | 24,916 | 7 320 pesos + cabeza | 315 |
| 102 | M3 derivación 3DSC: cabeza | 1.000 | 0.264 | K=0 | 544 | 612 |
| 102 | M3 derivación 3DSC: grad | 0.119 | 1.000 | K=7320 | 7,864 | 635 |
| 102 | M3 derivación 3DSC: mag | 0.762 | 1.000 | K=7344 | 7,888 | 629 |
| 102 | M3 derivación 3DSC: rand | 0.661 | 1.000 | K=7344 | 7,888 | 638 |
| 102 | M3 derivación 3DSC: anti | 0.428 | 1.000 | K=7320 | 7,864 | 631 |
| 102 | M3 derivación 3DSC: full | 0.305 | 1.000 | K=0 | 39,520 | 622 |



## 5. Barrido de presupuesto [MEDIDO]

### A-6. Barrido de presupuesto (semillas 101 y 102; mismo protocolo; K = pesos de la matriz que pueden cambiar, además de la cabeza propia de 544 parámetros)

| semilla | variante | K | Z1 en T2 | Z1 en T1 | exclusivos de Z1 | bytes exclusivos (idx+valor) |
|---|---|---|---|---|---|---|
| 101 | anti | 7320 | 1.000 | 0.527 | 7,864 | 62,912 |
| 101 | cabeza | 0 | 0.429 | 1.000 | 544 | 4,352 |
| 101 | grad | 366 | 1.000 | 0.403 | 910 | 7,280 |
| 101 | grad | 1464 | 1.000 | 0.184 | 2,008 | 16,064 |
| 101 | grad | 7320 | 1.000 | 0.437 | 7,864 | 62,912 |
| 101 | mag | 7344 | 1.000 | 0.701 | 7,888 | 63,104 |
| 101 | rand | 384 | 0.839 | 0.714 | 928 | 7,424 |
| 101 | rand | 1494 | 1.000 | 0.802 | 2,038 | 16,304 |
| 101 | rand | 7344 | 1.000 | 0.568 | 7,888 | 63,104 |
| 102 | anti | 7320 | 1.000 | 0.428 | 7,864 | 62,912 |
| 102 | cabeza | 0 | 0.264 | 1.000 | 544 | 4,352 |
| 102 | grad | 366 | 1.000 | 0.839 | 910 | 7,280 |
| 102 | grad | 1464 | 1.000 | 0.226 | 2,008 | 16,064 |
| 102 | grad | 7320 | 1.000 | 0.119 | 7,864 | 62,912 |
| 102 | mag | 7344 | 1.000 | 0.762 | 7,888 | 63,104 |
| 102 | rand | 384 | 0.908 | 0.528 | 928 | 7,424 |
| 102 | rand | 1494 | 1.000 | 0.806 | 2,038 | 16,304 |
| 102 | rand | 7344 | 1.000 | 0.661 | 7,888 | 63,104 |

## 6. Costes de memoria y cómputo [MEDIDO, salvo lo indicado]

- Memoria: Z0 = 159 232 B (39 808 × 4). Una segunda configuración derivada guarda solo su lista `Δ`: 7 280 B (K=366, 910 parámetros exclusivos), 16 064 B (K=1 464) o 62 912 B (K=7 320), frente a 159 232 B por copia completa; la variante `full` modifica 39 520 parámetros (316 160 B en formato índice+valor, más que una copia densa).
- Reconstrucción de Z1 desde Z0 en memoria: 3,5 µs (solo cabeza) a 7,5 µs (K=7 320); cambio Z0 ↔ Z1: 0,2–4 µs (`full`: 12–19 µs). Mediciones con dos procesos en paralelo (indicativas). Un forward de la red cuesta del orden de 0,5 ms por secuencia (medida previa, con ruido), de modo que el cambio de configuración es ≈1 % o menos.
- Tiempo de entrenamiento de T2: derivación ≈ 590–640 s, convencional 241–287 s, PackNet30 313–315 s. **No comparable:** la derivación se ejecutó con dos procesos simultáneos en 2 núcleos y su bucle aplica máscara y restauración sobre los 39 808 parámetros en cada paso sin optimizar; el trabajo matemático por paso es el mismo. No debe leerse como coste real del método.
- **No medido:** tiempo de inferencia por configuración (no se registró por separado) ni RAM del proceso; los bytes son los de las estructuras. No se registraron curvas de aprendizaje de T2 (sin probes), así que no hay comparación de velocidad de aprendizaje.

## 7. Pruebas de integridad [MEDIDO]

Las 7 comprobaciones del enunciado se hicieron en las **20 corridas** de Z1 (10 variantes × 2 semillas; tabla A-4 para las 12 de la corrida principal; el barrido imprimió `111111` en las 8 restantes) y se superaron en todas:
1. Z0 produce los mismos resultados tras entrenar Z1 (reevaluada desde el snapshot: igual).
2. Hash de Z0 intacto (`fnv` idéntico antes y después).
3. Z1 se modifica sin alterar Z0 (Z0 reconstruida desde disco con el mismo hash).
4. Parámetros compartidos identificados: todo `i ∉ S ∪ H` es bit a bit igual a Z0.
5. Los exclusivos se guardan y recuperan (`Δ` en disco).
6. Z1 reconstruida desde disco es bit a bit la entrenada y da los mismos resultados.
7. Sin referencias compartidas: la copia reconstruida tiene memoria distinta y modificarla no cambia el hash de Z0.
**Límite:** la protección es por construcción del programa (Z0 es un vector distinto que nunca llega al optimizador); la prueba confirma que no hay fuga, no mide un riesgo realista de fallo en un sistema de producción.

## 8. Limitaciones y fallos encontrados

1. **Z1 no conserva T1.** Con la cabeza 0, Z1 obtiene entre 0,12 y 0,84 en T1 según variante y semilla; con K ≈ 1 494 `rand` mantiene ≈ 0,80 (0,57–0,66 con K=7 344) y `grad` 0,12–0,44. Ninguna variante alcanza 0,9 (PackNet30 sí, porque su configuración de T1 excluye los pesos de T2). T1 solo queda a salvo porque **Z0 se guarda aparte**.
2. **La tarea T2 es casi la misma función que T1** (copiar los 8 primeros símbolos tras un retardo distinto: 48 frente a 128). Con 366 pesos y 544 de cabeza se llega a 1,000, y solo con la cabeza se llega a 0,26–0,43. El experimento mide en buena parte extender la longitud de una operación ya aprendida; **no demuestra** que la derivación sirva para capacidades realmente nuevas. Siguiendo el enunciado, no cambié el banco: documento el problema y propongo una alternativa (§10).
3. **Sin línea base de T2 desde cero ni curvas de aprendizaje:** no puedo cuantificar cuánto de T2 «se hereda» más allá de que Z0 con cabeza propia llega a 0,26–0,43 y de que se alcanza 1,000 con muy pocos pesos.
4. **Solo 2 semillas** (por tu instrucción) y 200 secuencias por evaluación: las diferencias entre variantes de T1 (por ejemplo 0,43 frente a 0,12 para `grad` en las dos semillas) muestran gran variación entre semillas; no hay intervalos fiables.
5. La asignación por gradiente se calcula una vez en Z0 y es global; no hay cuota por capa.
6. Comparaciones con M1/M2 usan entrenamientos previos no idénticos bit a bit (§3) y tiempos no comparables (§6).

## 9. Respuestas explícitas

- **¿Puede Z1 aprender T2 sin modificar Z0?** Sí, en las 20 corridas Z0 quedó idéntica bit a bit (T2 = 1,000 en todas las variantes con K ≥ 366 de `grad` o K ≥ 1 494 de `rand`).
- **¿Cuánto conocimiento de T1 hereda Z1?** Medido: Z0 con su cabeza 0 en T2 da 0,164 y 0,000; con cabeza propia y todo lo demás compartido, Z1 llega a 0,429 y 0,264. Esto indica que Z0 aporta algo de la función, pero **no está medida la herencia frente a entrenar desde cero**. Respecto a T1 dentro de Z1: parcial (0,12–0,84).
- **¿Cuántos parámetros necesita modificar realmente?** Con selección por gradiente, 366 pesos más 544 de cabeza (910 exclusivos, 2,3 % de la red) bastaron para 1,000 en las dos semillas. Con selección al azar hicieron falta ≈ 1 494 (a 384 se queda en 0,84 y 0,91).
- **¿Cuántos puede seguir compartiendo?** 38 898 de 39 808 (97,7 %) con K=366; 31 944 (80,2 %) con K=7 320.
- **¿El mecanismo de asignación identifica qué parámetros necesitan especializarse?** Parcialmente. A presupuesto pequeño (K≈366) `grad` supera al azar (1,000 frente a 0,84 y 0,91). A K=7 320 no discrimina: incluso el control negativo `anti` llega a 1,000. El solape con los pesos de T2 de PackNet30 es ≈ 0,20, igual al azar (0,21): coincide con el azar en lo que PackNet30 eligió. `grad` concentra 33–41 % de lo seleccionado (K=7 320) en la última capa. **Coste:** con K ≥ 1 464 `grad` deja a Z1 con peor T1 (0,12–0,44) que `rand` (0,57–0,81), lo cual sugiere que elige pesos que también usa T1 **[HIPÓTESIS, no verificada]**.
- **¿Se aprende T2 con menos parámetros que una copia completa?** Sí: 910–7 888 exclusivos frente a 39 520 de `full` y 39 808 de la convencional, con la misma precisión en T2 (1,000).
- **¿Qué coste añade la reconstrucción?** 3,5–7,5 µs por reconstrucción y 0,2–4 µs por cambio en memoria (indicativo), insignificante frente a un forward.
- **¿Qué limitaciones aparecen al separar parámetros compartidos?** Z1 pierde parte de T1 aunque Z0 esté a salvo (punto 1 de §8); la selección importa a presupuestos pequeños y perjudica la retención en Z1 con presupuestos mayores (compromiso medido); los exclusivos incluyen la cabeza.
- **¿Aporta algo que PackNet30 no tenga?** Medido: una segunda configuración completa y recuperable con 910 parámetros exclusivos (PackNet30 asignó 7 320 a T2 más cabeza) y Z0 sin podar. **No medido:** ventaja de capacidad en más tareas ni con tareas distintas; PackNet30 conserva T1 = 1,000 dentro de un único conjunto de pesos y deja 17 052 pesos libres tras T2. Almacenar Z0 completo (39 808) más cada Δ no es más barato que PackNet30 para dos tareas.
- Una reducción de almacenamiento **no** se presenta como ventaja de aprendizaje.

## 10. Criterios de decisión (§9 del enunciado), evaluados sin cambiar los criterios

| Criterio | Resultado |
|---|---|
| Z0 permanece intacta | **Sí** (20/20, bit a bit) |
| Z1 aprende T2 de forma reproducible | **Sí** (1,000 en 2/2 semillas para `grad` desde K=366 y `rand` desde K≈1 494) |
| Z1 conserva un rendimiento útil en T1 | **No** (0,12–0,84; ninguna variante ≥ 0,9) |
| Exclusivos < copia completa | **Sí** (910–7 888 frente a 39 520) |
| La compartición no introduce interferencias destructivas | **Parcial:** Z0 no se ve afectada; Z1 sí pierde parte de T1 |
| Reconstrucción y recuperación fiables | **Sí** |

**Conclusión sobre viabilidad [INTERPRETACIÓN]:** la derivación con copy-on-write es técnicamente viable y fiable (aislamiento exacto, reconstrucción bit a bit, coste mínimo) y permite aprender T2 con muy pocos parámetros exclusivos. Pero en este banco no está demostrado que sea más que *extender* una capacidad casi idéntica, la retención de T1 dentro de Z1 es insuficiente, y la asignación por gradiente solo ayuda a presupuestos muy pequeños.

## 11. Recomendación para el siguiente experimento

1. Repetir A con un T2 que no sea la misma función (propuesta: copia-inversa, o asociación) para ver si el mecanismo deriva capacidades nuevas; mantener copy-48 → copy-128 como caso de control.
2. Añadir la línea base T2 desde cero y registrar curvas de aprendizaje, para medir transferencia real.
3. Probar una asignación que combine la sensibilidad de T2 con la importancia de T1 (excluir lo que T1 necesita), dado el compromiso observado entre aprender T2 y retener T1 en Z1.
4. Aumentar a ≥ 3 semillas y evaluar con más secuencias.
No avanzo a B ni a C hasta que revises estos resultados.

---

# Apéndice — Tablas completas

### A-2. Parámetros: modificados, compartidos y solape con PackNet30

| semilla | variante | K permitidos | realmente modificados | permitidos sin cambio | exclusivos de Z1 (difieren de Z0, incl. cabeza) | compartidos con Z0 | solape con los pesos de la tarea 2 de PackNet30 |
|---|---|---|---|---|---|---|---|
| 101 | cabeza | 0 | 0 | 0 | 544 | 39,264 | – |
| 101 | grad | 7320 | 7320 | 0 | 7,864 | 31,944 | 0.200 |
| 101 | mag | 7344 | 7344 | 0 | 7,888 | 31,920 | 0.030 |
| 101 | rand | 7344 | 7344 | 0 | 7,888 | 31,920 | 0.216 |
| 101 | anti | 7320 | 7320 | 0 | 7,864 | 31,944 | 0.217 |
| 101 | full | 0 | 0 | 0 | 39,520 | 288 | – |
| 102 | cabeza | 0 | 0 | 0 | 544 | 39,264 | – |
| 102 | grad | 7320 | 7320 | 0 | 7,864 | 31,944 | 0.196 |
| 102 | mag | 7344 | 7344 | 0 | 7,888 | 31,920 | 0.064 |
| 102 | rand | 7344 | 7344 | 0 | 7,888 | 31,920 | 0.220 |
| 102 | anti | 7320 | 7320 | 0 | 7,864 | 31,944 | 0.213 |
| 102 | full | 0 | 0 | 0 | 39,520 | 288 | – |

### A-3. Costes

| semilla | variante | RAM/disco Z0 (B) | bytes exclusivos de Z1 (idx+valor) | copia completa (B) | reconstruir Z1 desde Z0 (µs) | cambiar Z0↔Z1 (µs) |
|---|---|---|---|---|---|---|
| 101 | cabeza | 159,232 | 4,352 | 159,232 | 3.5 | 0.2 |
| 101 | grad | 159,232 | 62,912 | 159,232 | 7.1 | 3.7 |
| 101 | mag | 159,232 | 63,104 | 159,232 | 7.2 | 4.1 |
| 101 | rand | 159,232 | 63,104 | 159,232 | 7.1 | 3.9 |
| 101 | anti | 159,232 | 62,912 | 159,232 | 7.3 | 3.4 |
| 101 | full | 159,232 | 316,160 | 159,232 | 18.8 | 14.9 |
| 102 | cabeza | 159,232 | 4,352 | 159,232 | 3.4 | 0.2 |
| 102 | grad | 159,232 | 62,912 | 159,232 | 5.8 | 3.0 |
| 102 | mag | 159,232 | 63,104 | 159,232 | 7.5 | 4.0 |
| 102 | rand | 159,232 | 63,104 | 159,232 | 7.5 | 3.8 |
| 102 | anti | 159,232 | 62,912 | 159,232 | 7.8 | 3.7 |
| 102 | full | 159,232 | 316,160 | 159,232 | 14.6 | 12.0 |

### A-4. Pruebas de integridad (1 = superada)

| semilla | variante | hash de Z0 intacto | parámetros no permitidos = Z0 (bit a bit) | Z0 reevaluada igual tras entrenar Z1 | Z1 reconstruida desde disco bit a bit | resultados iguales tras recargar | aislamiento (sin referencias compartidas) |
|---|---|---|---|---|---|---|---|
| 101 | cabeza | 1 | 1 | 1 | 1 | 1 | 1 |
| 101 | grad | 1 | 1 | 1 | 1 | 1 | 1 |
| 101 | mag | 1 | 1 | 1 | 1 | 1 | 1 |
| 101 | rand | 1 | 1 | 1 | 1 | 1 | 1 |
| 101 | anti | 1 | 1 | 1 | 1 | 1 | 1 |
| 101 | full | 1 | 1 | 1 | 1 | 1 | 1 |
| 102 | cabeza | 1 | 1 | 1 | 1 | 1 | 1 |
| 102 | grad | 1 | 1 | 1 | 1 | 1 | 1 |
| 102 | mag | 1 | 1 | 1 | 1 | 1 | 1 |
| 102 | rand | 1 | 1 | 1 | 1 | 1 | 1 |
| 102 | anti | 1 | 1 | 1 | 1 | 1 | 1 |
| 102 | full | 1 | 1 | 1 | 1 | 1 | 1 |

### A-5. Distribución por capa de los pesos permitidos (seleccionados / prunables de la capa)

| semilla | variante | capa 0 | capa 1 | capa 2 | capa 3 | capa 4 | capa 5 |
|---|---|---|---|---|---|---|---|
| 101 | anti | 978/5808 | 1723/5808 | 1361/5808 | 1508/5808 | 1305/5808 | 445/5808 |
| 101 | grad | 740/5808 | 1006/5808 | 1105/5808 | 917/5808 | 561/5808 | 2991/5808 |
| 101 | mag | 1224/5808 | 1224/5808 | 1224/5808 | 1224/5808 | 1224/5808 | 1224/5808 |
| 101 | rand | 1224/5808 | 1224/5808 | 1224/5808 | 1224/5808 | 1224/5808 | 1224/5808 |
| 102 | anti | 291/5808 | 1879/5808 | 1462/5808 | 2002/5808 | 930/5808 | 756/5808 |
| 102 | grad | 1294/5808 | 807/5808 | 745/5808 | 605/5808 | 1460/5808 | 2409/5808 |
| 102 | mag | 1224/5808 | 1224/5808 | 1224/5808 | 1224/5808 | 1224/5808 | 1224/5808 |
| 102 | rand | 1224/5808 | 1224/5808 | 1224/5808 | 1224/5808 | 1224/5808 | 1224/5808 |
