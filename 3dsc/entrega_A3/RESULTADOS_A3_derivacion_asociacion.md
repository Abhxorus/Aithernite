# Experimento A3 — Derivación hacia asociación (T1 = copy-48 en Z0, T2 = asociación en Z1)

Semillas 101 y 102; método por gradiente (como A2); presupuestos K = 1 000 y 3 000 pesos de matriz; línea base desde cero. Sin replay, enrutamiento ni memoria externa. Rótulos: [MEDIDO], [INTERPRETACIÓN], [HIPÓTESIS].

## Resultado en una línea [MEDIDO]
**Resultado negativo en las dos semillas:** con K=1 000 y K=3 000 la derivación llega a 0,37–0,45 en asociación y el entrenamiento desde cero a 0,61 (ambos lejos de 1,0). Z0 quedó intacta, el ahorro de memoria es real (41–46 %), pero Z1 queda por debajo de la línea base en las cuatro combinaciones. No se declara éxito.

## 1. Configuración y protocolo
- Código: `src/drhen_derive3.cpp`, copia de `drhen_derive2.cpp` (A2) con dos cambios: `T2 = 3` (asociación) y exclusivos declarados = K + 544 (cabeza) + 32 (embedding del marcador nuevo 13), en lugar del 910 fijo de A2. Todo lo demás es igual: 3 000 pasos, lote 16, lr 3e-3, misma cabeza de ranura 1, misma semilla de datos, mismas sondas y comprobaciones, Z0 cargada de los `Z0.bin` de A (hashes s101 `e95133098e27166c`, s102 `24c567396f84bbae`). Sin ajuste por semilla.
- Tarea asociación (definición del banco): 4 pares clave–valor (claves distintas 1–10, valores 1–10) + 48 símbolos de relleno + marcador 13 + 4 consultas (clave, valor puntuado); longitud 64 frente a 56 de copy-48, marcador distinto: función distinta, sin ambigüedad de etiquetas. Z0 con la cabeza 0 saca 0,286 (s101) y 0,355 (s102) en asociación [MEDIDO]: no la resuelve, pero supera el azar (~0,10); probablemente por acertar símbolos presentes en el contexto [HIPÓTESIS, no verificada].
- Línea base: desde cero, misma inicialización de Z0, todos los parámetros entrenables, mismos 3 000 pasos y datos. Se entrenó una vez por semilla (no depende de K).

## 2. Resultados por semilla [MEDIDO]
| Método | K | Excl. | Semilla | T2 en Z1 | T1 en Z1 | Z0 T1 antes→después | paso50/90/99 | entren. (s) | i1–i6 | hash Z0 antes=después |
|---|---|---|---|---|---|---|---|---|---|---|
| Desde cero | — | 39808 | 101 | 0.609 | n/a | 1.000→1.000 | 900/-1/-1 | 208 | 111111 | True |
| Gradiente | 1000 | 1576 | 101 | 0.366 | 0.137 | 1.000→1.000 | -1/-1/-1 | 212 | 111111 | True |
| Desde cero | — | 39808 | 102 | 0.608 | n/a | 1.000→1.000 | 900/-1/-1 | 209 | 111111 | True |
| Gradiente | 1000 | 1576 | 102 | 0.416 | 0.366 | 1.000→1.000 | -1/-1/-1 | 209 | 111111 | True |
| Gradiente | 3000 | 3576 | 101 | 0.393 | 0.276 | 1.000→1.000 | -1/-1/-1 | 194 | 111111 | True |
| Gradiente | 3000 | 3576 | 102 | 0.448 | 0.400 | 1.000→1.000 | -1/-1/-1 | 195 | 111111 | True |

### T-2 Memoria y costes (grad)

Z0 en T1 antes → después: 1,000 → 1,000 en todas las corridas; hash de Z0 idéntico antes y después; las 6 comprobaciones de integridad (i1–i6) pasaron en las 6 corridas. «T1 en Z1» es la retención (no era requisito): 0,14–0,40.
Pasos «−1» = nunca alcanzó ese nivel de precisión en las sondas.

## 3. Tablas agregadas [MEDIDO]
| Método | Excl. | T2 media (s101, s102) | T1 en Z1 media | Pasos a 50 % |
|---|---|---|---|---|
| Desde cero | 39 808 | 0,609 (0,609; 0,608) | n/a | 900 / 900 |
| Gradiente K=1 000 | 1 576 | 0,391 (0,366; 0,416) | 0,251 | no / no |
| Gradiente K=3 000 | 3 576 | 0,420 (0,393; 0,448) | 0,338 | no / no |

Ningún método alcanzó el 90 % ni el 99 %, por lo que no hay «pasos hasta los mismos niveles» más allá del 50 % (solo desde cero lo alcanza, en 900 pasos). Tiempos de entrenamiento: 208–209 s (desde cero), 209–212 s (K=1 000), 194–195 s (K=3 000), con dos procesos en paralelo; sin diferencia relevante.

## 4. Memoria y costes [MEDIDO / calculado del formato]

| K | Sem. | Excl. | Compartidos | Archivo Z1 (B) | Z0+Z1 (B) | Dos redes (B) | Ahorro | Recon. (µs) | Cambio (µs) | Infer. T2 200 seq (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1000 | 101 | 1576 | 38232 | 12616 | 171848 | 318464 | 46.0 % | 4.7 | 0.62 | 0.27 |
| 1000 | 102 | 1576 | 38232 | 12616 | 171848 | 318464 | 46.0 % | 3.6 | 0.49 | 0.24 |
| 3000 | 101 | 3576 | 36232 | 28616 | 187848 | 318464 | 41.0 % | 6.0 | 2.05 | 0.31 |
| 3000 | 102 | 3576 | 36232 | 28616 | 187848 | 318464 | 41.0 % | 5.9 | 1.99 | 0.29 |
| desde cero | 101 | 39808 | — | 159232 | 318464 | 318464 | 0 % | 14.2 | 11.34 | 0.25 |
| desde cero | 102 | 39808 | — | 159232 | 318464 | 318464 | 0 % | 14.3 | 11.47 | 0.31 |

Disco: Z0 159 232 B + archivo de deltas (8 + 8·excl. B). RAM: igual que en disco para Z0+Z1 almacenados; la red activa ocupa 159 232 B (parámetros float); una reconstrucción de Z1 requiere un segundo vector de 159 232 B mientras ambas estén cargadas (no se midió la RAM del proceso, solo el tamaño de los parámetros). Compartidos: 38 232 (K=1 000) y 36 232 (K=3 000) de 39 808.

## 5. Desglose por capa

| K | Sem. | capa 0 | capa 1 | capa 2 | capa 3 | capa 4 | capa 5 |
|---|---|---|---|---|---|---|---|
| 1000 | 101 | 305/5808 | 265/5808 | 169/5808 | 80/5808 | 4/5808 | 177/5808 |
| 1000 | 102 | 186/5808 | 335/5808 | 107/5808 | 16/5808 | 171/5808 | 185/5808 |
| 3000 | 101 | 512/5808 | 654/5808 | 690/5808 | 364/5808 | 21/5808 | 759/5808 |
| 3000 | 102 | 469/5808 | 528/5808 | 450/5808 | 216/5808 | 643/5808 | 694/5808 |

Exclusivos fuera de las capas: cabeza 544 + embedding marcador 13: 32 (siempre). Compartidos por capa = prunables_en_capa − seleccionados (+ resto de parámetros de la capa no seleccionables, comparten siempre).


## 6. Curvas de T2 (64 secuencias por sonda)

| Config | Sem. | 100 | 200 | 300 | 500 | 800 | 1000 | 1500 | 2000 | 3000 |
|---|---|---|---|---|---|---|---|---|---|---|
| scratch | 101 | 0.10 | 0.17 | 0.22 | 0.33 | 0.48 | 0.54 | 0.58 | 0.60 | 0.61 |
| scratch | 102 | 0.08 | 0.11 | 0.17 | 0.30 | 0.46 | 0.48 | 0.58 | 0.59 | 0.56 |
| grad K=1000 | 101 | 0.29 | 0.34 | 0.32 | 0.34 | 0.34 | 0.35 | 0.36 | 0.36 | 0.36 |
| grad K=1000 | 102 | 0.33 | 0.38 | 0.38 | 0.38 | 0.40 | 0.38 | 0.40 | 0.39 | 0.39 |
| grad K=3000 | 101 | 0.33 | 0.38 | 0.34 | 0.37 | 0.39 | 0.36 | 0.36 | 0.40 | 0.38 |
| grad K=3000 | 102 | 0.36 | 0.37 | 0.37 | 0.38 | 0.39 | 0.38 | 0.38 | 0.42 | 0.44 |

## 7. Interpretación [INTERPRETACIÓN]
- La derivación es **peor que entrenar desde cero en ambas semillas y ambos presupuestos** (0,37–0,45 frente a 0,61). Con estos datos no hay ventaja de precisión, ni de velocidad (nunca llega al 50 %; desde cero lo hace en 900 pasos).
- Las curvas de la derivación son casi planas desde el paso 100 (≈0,33–0,38) y K=3 000 solo añade ≈0,03 sobre K=1 000: a diferencia de A2, no se ve que más presupuesto cierre la brecha en este rango. No se probó K>3 000.
- En A2 (inversa) K=3 000 bastaba; aquí no. Es consistente con que la asociación requiere un mecanismo (búsqueda por clave) que unos pocos miles de pesos sobre Z0 no aportan, pero eso es [HIPÓTESIS].
- Hay que leer la comparación con cautela: **la línea base tampoco converge** (0,61 a 3 000 pasos; la inversa sí llegaba a 1,0). La ventaja de scratch es sobre un baseline incompleto; no sabemos si con más pasos ambos subirían.
- Lo que sí funciona: aislamiento de Z0 (hash idéntico, T1 1,000), reconstrucción exacta, ahorro de 41–46 % frente a dos redes y coste de cambio de 0,5–2 µs frente a ≈11 µs.
- Retención de T1 en Z1 (0,14–0,40) es mayor que en A2 (0,08–0,25), pero no era un criterio y con 2 semillas no se extrae conclusión.

## 8. Qué no se pudo medir / limitaciones / desviaciones
- No medido: K>3 000, más pasos, azar/magnitud en esta tarea, RAM de proceso real, tiempos de inferencia fiables (dos procesos simultáneos; 0,24–0,31 s por 200 secuencias sin diferencia clara).
- Línea base sin saturar (0,61); 2 semillas; 64 secuencias por sonda; precisión final con 200 secuencias; «precisión» es por símbolo puntuado.
- Desviaciones: (1) los exclusivos declarados ahora se calculan como K+576 (en A2 era 910 fijo; no afecta al entrenamiento); (2) la línea de log «PackNet30 asignó 7320 a T2» es un residuo informativo de A2, sin uso en A3; (3) Z0 cargada de A, no reentrenada; (4) la línea base se entrenó una vez por semilla y se compara con ambos K.
- Conclusión: hipótesis «Z1 aprende asociación con 1 000–3 000 pesos propios» **no respaldada**; ahorro de memoria e integridad respaldados. Siguiente paso a decidir conjuntamente; no se avanzó a composición ni a otras formas de compartición.
