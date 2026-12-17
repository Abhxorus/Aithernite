# Prueba M1 — almacenamiento y recuperación de configuraciones (resultados experimentales)

**Qué es:** informe de resultados, separado del diseño matemático. Código: `mt/drhen_memdim_test.cpp` (independiente; no modifica nada existente). Datos crudos: `mt/mdrun/s101..s103/`. Agregación: `summ_md.py`. Todo se ejecutó con el cerebro Hyena real y los pesos PackNet30 ya guardados (semillas 101–103, 5 tareas).

## 0. Alcance y lo que NO se hizo

Esta prueba compara cuatro **disposiciones de almacenamiento del mismo aprendizaje**: A (PackNet convencional: pesos + etiqueta int32, máscara aplicada en sitio), B (5 configuraciones completas), C (diferencial por parches; base = siempre activos + tarea 1), D (dispersa: un pool + etiquetas de 3 bits + lista de sobrescrituras, vacía aquí).
- **No es un experimento de aprendizaje.** No se reentrenó nada. Como las cuatro disposiciones guardan los mismos pesos, precisión por tarea, olvido y transferencia son **idénticos por construcción**; verifico que lo son (bit a bit y con el cerebro real), no que una disposición «aprenda mejor».
- Las pruebas de la Parte IV que dependen de aprender con configuraciones derivadas/no anidadas, reciclaje o recuperación combinada **no se realizaron** (no están implementadas y sus condiciones previas no se cumplen todavía).
- El enrutamiento no entra aquí: las secuencias de cambio usan etiquetas de tarea (oráculo) para aislar el coste de almacenamiento.

## 1. Resumen

**Funciona**
- Las 4 disposiciones reconstruyen las 5 configuraciones **bit a bit** (15/15 por disposición) y el cerebro obtiene exactamente la misma precisión que con la definición de referencia (15/15). Media 0,885 (copy-48 1,000; copy-128 1,000; copia-inversa 0,905; asociación 0,556; recuperación 0,963).
- **Memoria:** completas 796 160 B; PackNet con etiqueta int32 y diferencial 318 464 B (0,40×); dispersa con etiquetas de 3 bits 174 161 B (0,22×).

**Compromisos medidos (no hay una disposición mejor en todo)**
- **Cambio de configuración (SWITCH, 2 000 cambios aleatorios entre tareas):** completas residentes 2,8 µs (copia de 160 KB); diferencial 5,3 µs (escribe ≈9 300 valores); PackNet 124 µs y dispersa 193 µs (recorren las 39 808 etiquetas; sin índice invertido ni optimización). Reconstrucción desde cero: 3,0 / 12,8 / 89 / 130 µs (B/C/A/D).
- **Lo que esto significa:** el ahorro de memoria de D se paga con tiempo de cambio si se recorren etiquetas (un índice por propietario lo reduciría al nivel de C pero cuesta lo mismo que C en bytes). Un forward del cerebro cuesta del orden de 0,5 ms por secuencia (medida de la ronda 4, con ruido): cambiar de configuración con PackNet/D en cada prompt añadiría 25–40 % de cómputo; con B/C, ≈1 %.

**Falla / límites**
- **Sin capacidad libre:** tras la tarea 5 quedan 0 parámetros podables sin asignar (PackNet30 da el 30 % de lo libre a cada tarea y la última recibe el resto). Una sexta tarea no cabe sin reciclar; reciclado no probado.
- **Escribir en pesos compartidos daña a todos los que los leen:** ruido relativo del 5 % en los pesos de la tarea 1 (leídos por las 5 configuraciones) hunde las cinco (precisión 0,19–0,49); el mismo ruido en los pesos de la última tarea (leídos por 1 configuración) no cambia nada. **Salvedad:** no está aislado el efecto de «número de configuraciones que leen» del de magnitud y cantidad de pesos (PackNet asigna primero los de mayor magnitud; el grupo 1 tiene 10 476 pesos, el último 8 334 pero de menor magnitud). Es coherente con la regla «un parámetro compartido es de solo lectura», no la demuestra.
- **Lo que la dimensión de memoria no aporta aquí:** la configuración reconstruida es idéntica a la de PackNet; el forward es el mismo. Las diferencias son solo de bytes y de coste de cambio.

## 2. Corrección de un error mío durante esta prueba

La contabilidad que entregué en el documento matemático (versión anterior) trataba los 4 960 parámetros con `alloc = −1` como «libres» y los excluía de cada configuración; la «reconstrucción exacta» se verificaba contra esa misma definición, por lo que no detectaba el error. Al ejecutar el cerebro real (precisión 0) lo detecté. Son parámetros **siempre activos** (normalizaciones, sesgos, etc.; no podables) y pertenecen a las cinco configuraciones. Corregí `analisis_memdim.py`, el documento matemático (aviso al inicio y §7.4/§10) y este informe. El diferencial pasó de 278 784 B (0,35×) a 318 464 B (0,40×).

## 3. Interpretación para la hipótesis 3DSC

- PackNet30 ya es una representación compacta de configuraciones anidadas con pool compartido. Lo medido es coherente con la formulación («C incluye a PackNet»), pero **no muestra una ventaja de la dimensión de memoria sobre PackNet** en este banco.
- La parte de la formulación que sí podría aportar —configuraciones no anidadas, derivadas con sobrescritura, reciclaje, recuperación con rechazo— no se ha probado. Para probarla hay que cambiar el algoritmo de aprendizaje, no solo el almacenamiento.
- El rendimiento del cerebro está limitado por la capacidad (asociación ≈0,56), que ningún diseño de almacenamiento resuelve.

---

# Apéndice — Tablas completas

### M1-1. Reconstrucción y exactitud (cerebro real, 3 semillas × 5 tareas)

| disposición | configuraciones bit-exactas | precisión = referencia (15 pares) | reconstrucción desde cero, mediana de medianas (µs) |
|---|---|---|---|
| A_packnet | 15/15 | 15/15 | 89.1 |
| B_completas | 15/15 | 15/15 | 3.0 |
| C_diferencial | 15/15 | 15/15 | 12.8 |
| D_dispersa_ref | 15/15 | 15/15 | 129.7 |

Precisión por tarea (idéntica en las 4 disposiciones): copy-48 1.000; copy-128 1.000; copia-inversa 0.905; asociacion 0.556; recuperacion 0.963; media 0.885

### M1-2. Memoria (bytes, por semilla; idéntica en las 3)

| disposición | RAM de la estructura | disco (archivos escritos) | relativo a B |
|---|---|---|---|
| A_packnet | 318,464 | 318,464 | 0.40× |
| B_completas | 796,160 | 796,160 | 1.00× |
| C_diferencial | 318,464 | 318,464 | 0.40× |
| D_dispersa_ref | 174,161 | 174,161 | 0.22× |

### M1-3. SWITCH entre configuraciones (2000 cambios aleatorios; tiempo medio por cambio, elementos escritos)

| disposición | tiempo medio (µs), 3 semillas | rango | elementos escritos por cambio |
|---|---|---|---|
| A_packnet | 123.6 | 112.7–144.3 | 9274 |
| B_completas | 2.8 | 2.8–2.9 | 31787 |
| C_diferencial | 5.3 | 4.7–6.3 | 9274 |
| D_dispersa_ref | 193.1 | 178.6–215.3 | 9274 |

### M1-4. Capacidad tras cada tarea (semilla 101; idéntica en las 3)

| tras la tarea | parámetros propios | acumulados podables | podables sin asignar | siempre activos |
|---|---|---|---|---|
| copy-48 | 10476 | 10476 | 24372 | 4960 |
| copy-128 | 7320 | 17796 | 17052 | 4960 |
| copia-inversa | 5130 | 22926 | 11922 | 4960 |
| asociacion | 3588 | 26514 | 8334 | 4960 |
| recuperacion | 8334 | 34848 | 0 | 4960 |

### M1-5. Fallo: ruido relativo del 5 % en los pesos de un solo grupo, evaluando las 5 configuraciones (precisión; 3 semillas)

| ruido en pesos de | nº de configuraciones que lo leen | copy-48 | copy-128 | copia-inversa | asociacion | recuperacion |
|---|---|---|---|---|---|---|
| ninguno | 0 | 1.000 | 1.000 | 0.905 | 0.556 | 0.963 |
| siempre_activos | 5 | 0.999 | 1.000 | 0.870 | 0.543 | 0.956 |
| copy-48 | 5 | 0.354 | 0.487 | 0.214 | 0.218 | 0.187 |
| copy-128 | 4 | 1.000 | 1.000 | 0.890 | 0.560 | 0.959 |
| copia-inversa | 3 | 1.000 | 1.000 | 0.888 | 0.557 | 0.962 |
| asociacion | 2 | 1.000 | 1.000 | 0.905 | 0.559 | 0.958 |
| recuperacion | 1 | 1.000 | 1.000 | 0.905 | 0.556 | 0.962 |
