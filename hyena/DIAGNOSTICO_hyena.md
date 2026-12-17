# Diagnóstico: ¿arquitectura o entrenamiento? (Hyena, semilla 101 salvo indicación)

## 1. Asociación entrenada sola desde cero (exactitud por símbolo en el conjunto de evaluación)
| Variante | Parámetros | Pasos | Asociación |
|---|---|---|---|
| Hyena base (5×d24, orden 2), lr 3e-3 | 28,912 | 6000 | 0.561 |
| igual, lr 1e-3 | 28,912 | 6000 | 0.574 |
| 3 capas × d40, ancho filtro 16 | 27,696 | 6000 | 0.557 |
| orden 3, 4 capas × d24 | 29,240 | 6000 | 0.581 |
| 2 capas × d48, ancho filtro 16 | 25,584 | 6000 | 0.651 |
| base, 12,000 pasos (cosine más largo) | 28,912 | 12000 | 0.769 |
| SSM multiescala (referencia) | 28,548 | 6000 | 0.996 |
(En el experimento de cinco tareas, tras la fase 4: 0.601 ± 0.024, 5 semillas.)

## 2. Retención copy-48 → copia inversa (disparadores distintos, sin copy-128 de por medio), exactitud en copy-48 tras la 2.ª fase
Hyena: 0.079 (s101), 0.085 (s102). SSM: 0.108 (s101), 0.087 (s102). Ambos olvidan por completo.

## 3. Revisión del código frente al paper (Poli et al. 2023)
Coincide: proyección a (N+1) canales, convolución corta depthwise causal, recurrencia de orden N con compuertas, filtros largos implícitos generados por FFN con activación seno sobre una codificación posicional, ventana exponencial por canal, término de sesgo (skip), proyección de salida. Gradiente verificado contra diferencias finitas (~1e-9), causalidad y lote verificados.
Diferencias mías (no verificadas contra el código oficial; algunas de memoria): FFN de 3 capas con ancho 32 y frecuencia seno 6 (el paper usa mayor profundidad/ancho y frecuencia mayor); 4 frecuencias posicionales; decaimientos fijos 0.5→0.005 con normalización sqrt(2α) añadida por mí; sin bloque MLP tras el mezclador (en el Transformer-Hyena sí lo hay); sin ajuste de lr (el paper recomienda lr menores) y sin exención de weight decay para los parámetros de filtro; escala muy pequeña (d 24-48), donde el paper no reporta resultados.

## 4. Conclusión
- Retención: el olvido es propio del entrenamiento secuencial sin protección; el SSM también lo sufre en esta prueba (0.09-0.11). No hay evidencia de que la arquitectura Hyena retenga peor por sí misma. En el experimento de cinco tareas el SSM retenía más (0.42 de media en copy-48), pero con enorme varianza entre semillas.
- Asociación: no es un error de implementación (copias y recuperación se aprenden al 100 %, gradientes correctos). Tampoco es el lr ni la forma. Con 12,000 pasos sube a 0.77 y sigue creciendo, y 2×d48 mejora algo: es un problema de eficiencia de aprendizaje de la recuperación por contenido a esta escala, no un techo duro. No se descarta que alguna de las diferencias del apartado 3 (MLP, FFN del filtro) influya; no se probó.
- Limitaciones: 1-2 semillas por variante; asociación de un solo tipo (pares en posiciones fijas).
