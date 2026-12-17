# Experimento A2b — Curva de presupuesto (derivación por gradiente, T1 = copy-48, T2 = copia-inversa)

Ejecutado tras aprobación explícita. Solo semillas 101 y 102, solo el método B (gradiente), mismo código (`drhen_derive2.cpp`, sin cambios), misma Z0 (hashes de A2), mismos 3 000 pasos y datos. Único cambio: `--budget K` (pesos de matriz). Los exclusivos reales son **K + 576** (544 de cabeza + 32 del embedding del marcador nuevo). El punto K=334 (910 exclusivos) es el de A2, no se repitió. Rótulos: [MEDIDO], [INTERPRETACIÓN], [HIPÓTESIS].

## 1. Resultados [MEDIDO]
| K matriz | Exclusivos | T2 s101 | T2 s102 | Pasos a 90 % (s101 / s102) | Pasos a 99 % (s101 / s102) |
|---|---|---|---|---|---|
| 334 (A2) | 910 | 0,753 | 0,619 | no / no | no / no |
| 1 000 | 1 576 | 0,884 | 0,967 | no / 1 600 | no / no |
| 3 000 | 3 576 | 1,000 | 1,000 | 1 600 / 700 | 2 300 / 1 600 |
| 8 000 | 8 576 | 1,000 | 1,000 | 800 / 600 | 1 300 / 1 200 |
| 34 848 (todas las matrices) | 35 424 | 1,000 | 1,000 | 600 / 600 | 1 100 / 900 |
| Desde cero (A2) | 39 808 | 1,000 / 0,999 | | 700 / 900 | 1 100 / 1 800 |

Z1 en T1 (no exigido): 0,08–0,11 en todos los presupuestos (se pierde T1 con la cabeza 0 y el cuerpo modificado). Z0 intacta (hash idéntico, T1 1,000) y las 6 comprobaciones de integridad pasaron en las 10 corridas. Tabla completa: `datos/tabla_curva.md`; curvas: `datos/derrun2b/K*/s*/curvas.csv`.

## 2. Almacenamiento [MEDIDO / calculado]
Z0 = 159 232 B; Z1 = 8 + 8·exclusivos B (índice + valor). Z0+Z1: K=1 000 → 171 840 B; K=3 000 → 187 848 B; K=8 000 → 227 848 B (frente a 318 464 B de dos redes, 46 %, 41 % y 28 % menos). K=34 848 → Z1 de 283 400 B, **mayor que una copia densa** (159 232 B): ahí la lista de deltas no compensa. [Cálculo a partir del formato; los tiempos de reconstrucción no se volvieron a medir en este experimento.]

## 3. Interpretación [INTERPRETACIÓN]
- El umbral para igualar al entrenamiento desde cero en precisión final está **entre 1 000 y 3 000 pesos de matriz** (1 576–3 576 exclusivos), con 2 semillas y sin puntos intermedios; no se puede afinar más. La mejora con el presupuesto es monótona en las dos semillas.
- En **precisión final** la derivación alcanza a desde cero con ≈9 % de los parámetros (3 576 de 39 808).
- En **velocidad** no hay ventaja clara con presupuestos pequeños: a 99 % en K=3 000 tarda 2 300/1 600 pasos frente a 1 100/1 800 desde cero. Con K=8 000 es similar (1 300/1 200) y solo con todas las matrices entrenables (900–1 100) es algo más rápida que desde cero, que ya es la misma red con la inicialización de Z0 (ventaja pequeña, 2 semillas, sondas de 64 secuencias).
- El ahorro de memoria existe pero se reduce al subir K; a K=8 000 el ahorro es 28 %.
- Conclusión: la brecha de A2 se debía al presupuesto (910 era insuficiente), no a imposibilidad de derivar hacia una tarea distinta. Esto respalda la hipótesis (a) y (b) de A2 y no respalda ventaja de velocidad.

## 4. Limitaciones
2 semillas; una sola tarea distinta; la selección por gradiente se calcula una vez sobre Z0; K=334 viene de otra ejecución (mismo código, mismo protocolo); umbrales de pasos con sondas gruesas (64 secuencias cada 100 pasos); tiempos de entrenamiento 216–228 s con dos procesos en paralelo, no comparables con A2 en términos absolutos; no se evaluaron azar/magnitud con estos presupuestos. No se ha probado la capa 0 completa; queda para decisión conjunta.
