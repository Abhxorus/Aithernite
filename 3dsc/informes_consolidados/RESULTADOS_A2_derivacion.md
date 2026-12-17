# Experimento A2 — Derivación hacia una tarea diferente (T1 = copy-48, T2 = copia-inversa)

**Resultado en una línea [MEDIDO]:** con 910 parámetros exclusivos, la derivación **no** aprende copia-inversa como lo hace un entrenamiento desde cero (desde cero 1,000 y 0,999; gradiente 0,753 y 0,619; magnitud 0,310 y 0,280; azar 0,242 y 0,246). Z0 permaneció intacta y la reconstrucción fue exacta. Resultado negativo reproducido en las dos semillas.

Solo semillas 101 y 102; sin barridos de presupuesto, sin tercera semilla ni composición/enrutamiento/abstención/replay. Código: `mt/drhen_derive2.cpp` (copia independiente de `drhen_derive.cpp` del Experimento A; nada original modificado). Datos: `mt/derrun2/`. Agregación: `summ_der2.py`. Rótulos: **[MEDIDO]**, **[INTERPRETACIÓN]**, **[HIPÓTESIS]**.

## 1. Verificación previa de las tareas [MEDIDO]
- Definiciones del banco existente (`make_batch`, tareas 0 y 2): los prompts de copy-48 e inversa tienen la **misma longitud (57)** y el mismo formato (8 símbolos + 48 de relleno + marcador); difieren solo en el marcador final (11 frente a 12) y en la salida (los 8 símbolos en orden o invertidos).
- Función distinta: la salida coincide en ambas solo cuando los 8 símbolos son un palíndromo (frecuencia 9×10⁻⁵ en 100 000 muestras; esperado 10⁻⁴). Z0 (copy-48, cabeza 0) obtiene 0,110 y 0,120 en inversa: no la resuelve.
- Sin ambigüedad de etiquetas: marcadores distintos y ranuras de cabeza distintas (Z0 usa la cabeza 0; T2 usa la cabeza 1 en todos los métodos).
- **Marcador nuevo:** el token 12 nunca aparece en T1, por lo que su embedding no está entrenado en Z0. En las derivaciones esa fila (32 parámetros) se declara **exclusiva y entrenable**, y cuenta dentro del presupuesto.

## 2. Configuración exacta
- Arquitectura, optimizador, lote 16, lr 3e-3, 3 000 pasos, datos de T2 con la misma semilla de flujo (`seed·104729+13+1`) en los cuatro métodos; evaluación final con 200 secuencias (semilla fija); sondas de la curva cada 100 pasos con 64 secuencias fijas.
- **Z0 reutilizado legítimamente:** se carga el `Z0.bin` del Experimento A (mismo protocolo; hash registrado: s101 `e95133098e27166c`, s102 `24c567396f84bbae`; T1 = 1,000 reproducido) en lugar de reentrenarlo.
- **A. Desde cero:** partir de la **misma inicialización** que tuvo Z0, todos los parámetros entrenables, solo T2.
- **B/C/D:** Z1 parte de Z0 con la cabeza 1 copiada de la 0. Presupuesto exacto de **910 exclusivos = 544 de cabeza + 32 del embedding del marcador nuevo + 334 pesos de matriz**. B: los 334 de mayor sensibilidad (gradiente cuadrático medio de la pérdida de T2 en Z0, 64 lotes; global). C: 334 al azar, cupos por región con reparto exacto. D: los 334 de mayor |w| por región. Todo lo demás se restaura bit a bit a Z0 tras cada paso.

## 3. Resultados por semilla [MEDIDO]

### T-1. Tabla comparativa por semilla (precisión por símbolo; 200 secuencias en la evaluación final)

| semilla | método | T2 final | pasos a 50 % / 90 % / 99 % (sondas cada 100 pasos, 64 sec.) | Z1 en T1 | Z0 en T1 antes → después | exclusivos declarados / reales | compartidos con Z0 | entrenamiento (s) |
|---|---|---|---|---|---|---|---|---|
| 101 | A. Desde cero (solo T2) | 1.000 | 500 / 700 / 1100 | n/a | 1.000 → 1.000 | red independiente de 39 808 / – | – (1 760 coinciden bit a bit con Z0 por ser constantes de inicialización, no es compartición) | 236 |
| 101 | B. Derivación por gradiente | 0.753 | 500 / -1 / -1 | 0.100 | 1.000 → 1.000 | 910 / 910 | 38,898 | 246 |
| 101 | C. Derivación aleatoria | 0.242 | -1 / -1 / -1 | 0.236 | 1.000 → 1.000 | 910 / 910 | 38,898 | 240 |
| 101 | D. Derivación por magnitud | 0.310 | -1 / -1 / -1 | 0.116 | 1.000 → 1.000 | 910 / 910 | 38,898 | 232 |
| 102 | A. Desde cero (solo T2) | 0.999 | 500 / 900 / 1800 | n/a | 1.000 → 1.000 | red independiente de 39 808 / – | – (1 760 coinciden bit a bit con Z0 por ser constantes de inicialización, no es compartición) | 249 |
| 102 | B. Derivación por gradiente | 0.619 | 300 / -1 / -1 | 0.165 | 1.000 → 1.000 | 910 / 910 | 38,898 | 247 |
| 102 | C. Derivación aleatoria | 0.246 | -1 / -1 / -1 | 0.226 | 1.000 → 1.000 | 910 / 910 | 38,898 | 248 |
| 102 | D. Derivación por magnitud | 0.280 | -1 / -1 / -1 | 0.254 | 1.000 → 1.000 | 910 / 910 | 38,898 | 234 |

(-1 = umbral no alcanzado en las sondas.)


### T-2. Curva de aprendizaje en T2 (precisión en 64 secuencias fijas)

| semilla | método | 100 | 200 | 300 | 500 | 800 | 1000 | 1500 | 2000 | 3000 |
|---|---|---|---|---|---|---|---|---|---|---|
| 101 | A. Desde cero (solo T2) | 0.10 | 0.19 | 0.33 | 0.61 | 0.95 | 0.96 | 1.00 | 1.00 | 1.00 |
| 101 | B. Derivación por gradiente | 0.12 | 0.43 | 0.44 | 0.53 | 0.53 | 0.54 | 0.63 | 0.70 | 0.75 |
| 101 | C. Derivación aleatoria | 0.11 | 0.13 | 0.13 | 0.17 | 0.19 | 0.21 | 0.24 | 0.25 | 0.27 |
| 101 | D. Derivación por magnitud | 0.11 | 0.12 | 0.20 | 0.26 | 0.27 | 0.27 | 0.29 | 0.29 | 0.32 |
| 102 | A. Desde cero (solo T2) | 0.11 | 0.09 | 0.18 | 0.56 | 0.88 | 0.95 | 0.98 | 1.00 | 1.00 |
| 102 | B. Derivación por gradiente | 0.35 | 0.45 | 0.52 | 0.52 | 0.56 | 0.56 | 0.57 | 0.61 | 0.64 |
| 102 | C. Derivación aleatoria | 0.10 | 0.10 | 0.12 | 0.14 | 0.17 | 0.18 | 0.22 | 0.25 | 0.25 |
| 102 | D. Derivación por magnitud | 0.10 | 0.13 | 0.21 | 0.23 | 0.25 | 0.27 | 0.31 | 0.32 | 0.30 |


### T-3. Memoria real y costes

| semilla | método | bytes de Z0 | archivo de Z1 (bytes) | Z0 + Z1 almacenados | dos redes completas | ahorro frente a dos redes | reconstruir Z1 (µs) | cambiar Z0↔Z1 (µs) | inferencia 200 sec. T2 / Z0 en T1 (s) |
|---|---|---|---|---|---|---|---|---|---|
| 101 | A. Desde cero (solo T2) | 159,232 | 159,232 | 318,464 | 318,464 | 0.0 % | 15.4 | 12.3 | 0.37 / 0.32 |
| 101 | B. Derivación por gradiente | 159,232 | 7,288 | 166,520 | 318,464 | 47.7 % | 3.4 | 0.2 | 0.30 / 0.34 |
| 101 | C. Derivación aleatoria | 159,232 | 7,288 | 166,520 | 318,464 | 47.7 % | 3.9 | 0.7 | 0.44 / 0.46 |
| 101 | D. Derivación por magnitud | 159,232 | 7,288 | 166,520 | 318,464 | 47.7 % | 4.1 | 0.6 | 0.41 / 0.41 |
| 102 | A. Desde cero (solo T2) | 159,232 | 159,232 | 318,464 | 318,464 | 0.0 % | 22.5 | 18.0 | 0.38 / 0.40 |
| 102 | B. Derivación por gradiente | 159,232 | 7,288 | 166,520 | 318,464 | 47.7 % | 3.6 | 0.4 | 0.31 / 0.41 |
| 102 | C. Derivación aleatoria | 159,232 | 7,288 | 166,520 | 318,464 | 47.7 % | 3.5 | 0.4 | 0.40 / 0.33 |
| 102 | D. Derivación por magnitud | 159,232 | 7,288 | 166,520 | 318,464 | 47.7 % | 3.8 | 0.5 | 0.29 / 0.45 |



## 4. Interpretación [INTERPRETACIÓN]
- **Frente a entrenar desde cero:** ninguna derivación con 910 exclusivos iguala al entrenamiento desde cero en T2. La mejor (gradiente) llega a 0,62–0,75 y se estanca; desde cero alcanza el 99 % entre 1 100 y 1 800 pasos. **No hay ventaja de precisión final.**
- **Velocidad inicial:** la derivación por gradiente sube más rápido al principio (0,43–0,45 a 200 pasos frente a 0,19 y 0,09 desde cero) y llega al 50 % en 300–500 pasos (desde cero: 500), pero después se estanca; con 64 secuencias por sonda esta diferencia temprana es pequeña y está sujeta a ruido.
- **La asignación importa en esta tarea:** gradiente ≫ magnitud ≈ azar (0,62–0,75 frente a 0,24–0,31). En el Experimento A esa diferencia solo aparecía con presupuestos muy pequeños; aquí aparece con 910.
- **Economía:** Z0 + Z1 ocupan 166 520 B frente a 318 464 B de dos redes (47,7 % menos), la reconstrucción de Z1 tarda 3,4–4,1 µs y el cambio Z0↔Z1 0,2–0,7 µs (frente a 12–23 µs al cambiar entre dos redes completas). **No es una comparación equivalente:** Z1 obtiene 0,25–0,75 y la red desde cero 1,000, así que el ahorro no compra el mismo rendimiento. Según el enunciado, menos parámetros exclusivos no implica superioridad.
- **Conservación [medida, no exigida]:** Z0 en T1 1,000 antes y después (hash idéntico). Z1 en T1: 0,10–0,25 (la cabeza 0 con el cuerpo modificado); no se conserva.
- **Tiempo:** entrenamientos de ≈232–249 s en todos los métodos (secuencias de 57 tokens); sin diferencia apreciable. Inferencia de 200 secuencias entre 0,29 y 0,46 s en cualquier configuración, con dos procesos simultáneos: **sin diferencia medible**.

## 5. Hipótesis respaldadas y pendientes
**Respaldadas por las medidas [dos semillas]:** (i) el aislamiento de Z0 y la reconstrucción exacta funcionan también con una tarea diferente; (ii) la selección por gradiente es muy superior al azar y a la magnitud con 910 exclusivos.
**No respaldadas:** que 910 exclusivos basten para aprender una función distinta; que la derivación supere a entrenar desde cero en precisión.
**Pendientes [HIPÓTESIS, sin probar aquí porque se excluyeron los barridos]:** (a) que el presupuesto necesario crezca con la diferencia entre tareas (en A bastaron 366 pesos para copy-128; aquí 334 no bastan para inversa); (b) que más presupuesto cierre la brecha con el entrenamiento desde cero; (c) que reutilizar Z0 acelere el aprendizaje con presupuestos mayores.

## 6. Limitaciones y resultados negativos
- Resultado principal negativo (criterio «Z1 aprende T2 con pocos exclusivos» **no cumplido**); sí se cumplen Z0 intacta, reconstrucción exacta y reproducción del patrón en las dos semillas.
- Solo 2 semillas y 200 secuencias en la evaluación final (64 en las curvas); sin intervalos.
- Un único presupuesto (910) fijado por el enunciado; no se puede decir dónde cruzaría el entrenamiento desde cero.
- La fila de embedding del marcador nuevo se contabilizó dentro del presupuesto; dejarla fija y aleatoria sería otra variante (no probada).
- Evaluación de tiempos con dos procesos simultáneos: indicativos.
- Z0 proviene del Experimento A (no reentrenado aquí).

## 7. Integridad
Las 5 comprobaciones obligatorias se superaron en las 8 corridas (tabla T-4): Z0 sin cambios (hash antes = después), compartidos reconstruidos bit a bit, Z1 guardada y cargada desde disco con resultados iguales, reconstrucción = parámetros efectivos y exclusivos reales = 910 declarados en B/C/D. La protección de Z0 es por construcción del programa (vector aparte que nunca llega al optimizador).

---

# Apéndice — Tablas completas

### T-4. Integridad (1 = superada) y hashes

| semilla | método | Z0 hash intacto | compartidos = Z0 bit a bit | Z0 reevaluada igual | Z1 reconstruida = efectiva bit a bit | guardar/cargar da mismos resultados | aislamiento | exclusivos reales = declarados | hash Z0 antes = después |
|---|---|---|---|---|---|---|---|---|---|
| 101 | scratch | 1 | n/a | 1 | 1 | 1 | 1 | n/a | 1 (e95133098e27166c) |
| 101 | grad | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 (e95133098e27166c) |
| 101 | rand | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 (e95133098e27166c) |
| 101 | mag | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 (e95133098e27166c) |
| 102 | scratch | 1 | n/a | 1 | 1 | 1 | 1 | n/a | 1 (24c567396f84bbae) |
| 102 | grad | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 (24c567396f84bbae) |
| 102 | rand | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 (24c567396f84bbae) |
| 102 | mag | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 (24c567396f84bbae) |
