# Control transformer para `nextchar` (TinyGPT, CPU)

Corpus sintético del laboratorio SNN (40000 símbolos, 27 clases). Entrenamiento con el 90 % inicial; «fuera de muestra» = 10 % final nunca visto. «En muestra» recorre todo el corpus, como la evaluación SNN del paso 6. Semillas: 2 (1–2). Media ± desviación estándar.

## Techos de referencia (consulta exacta por contexto)

| Contexto | En muestra: acierto | bits | Fuera de muestra: acierto | bits |
|---|---|---|---|---|
| 16 | 90.6 % | 0.277 | 85.4 % | 0.901 |

Con contextos largos la consulta exacta en muestra memoriza el corpus (techo engañoso); el valor útil es el de fuera de muestra.

## Resultados

| Configuración | Ctx | Predicciones vistas | Parámetros | En muestra | Fuera de muestra | bits (fuera) | MAC/decisión | s/semilla |
|---|---|---|---|---|---|---|---|---|
| `k16_1M` (contexto 16, 1 000 000 predicciones) | 16 | 1000000 | 59616 | 86.3 % ± 0.2 | 86.0 % ± 0.2 | 0.455 ± 0.005 | 59664 | 58.1 ± 0.6 |

## Comparación con el laboratorio SNN archivado (paso 6, `reports/arch_lab_step6`)

Contexto 2, 6000 episodios, evaluación en muestra, 5 semillas. **Diferencia importante:** allí cada episodio daba solo una recompensa ±1 (aprendizaje por refuerzo); aquí cada ejemplo da el símbolo correcto (entropía cruzada). Mismo número de ejemplos, mucha más información por ejemplo.

| Arquitectura | Eval en muestra | Operaciones/decisión | Parámetros o sinapsis |
|---|---|---|---|
| Mejor política constante | 21.2 % | — | — |
| `ann_counts` (MLP, refuerzo) | 37.6 % ± 3.3 | 2646 MAC | 2792 |
| `eprop_symmetric` (SNN) | 33.6 % ± 4.3 | 47595 eventos | 14066 |
| `stab_all` (SNN) | 27.4 % ± 10.6 | 47643 eventos | 14066 |

Tiempo total: 142.3 s (un hilo, CPU). Detalle en `results.csv` y `curves.csv`.
