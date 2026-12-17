# Control transformer para `nextchar` (TinyGPT, CPU)

Corpus sintético del laboratorio SNN (40000 símbolos, 27 clases). Entrenamiento con el 90 % inicial; «fuera de muestra» = 10 % final nunca visto. «En muestra» recorre todo el corpus, como la evaluación SNN del paso 6. Semillas: 5 (1–5). Media ± desviación estándar.

## Techos de referencia (consulta exacta por contexto)

| Contexto | En muestra: acierto | bits | Fuera de muestra: acierto | bits |
|---|---|---|---|---|
| 2 | 60.1 % | 1.376 | 59.5 % | 1.376 |
| 3 | 77.2 % | 0.792 | 77.2 % | 0.797 |
| 16 | 90.6 % | 0.277 | 85.4 % | 0.901 |

Con contextos largos la consulta exacta en muestra memoriza el corpus (techo engañoso); el valor útil es el de fuera de muestra.

## Resultados

| Configuración | Ctx | Predicciones vistas | Parámetros | En muestra | Fuera de muestra | bits (fuera) | MAC/decisión | s/semilla |
|---|---|---|---|---|---|---|---|---|
| `k2_igual_presupuesto` | 2 | 6000 | 58944 | 44.1 % ± 0.7 | 44.7 % ± 0.7 | 2.662 ± 0.030 | 56976 | 0.3 ± 0.0 |
| `k2_igual_presupuesto_pequeno` | 2 | 6000 | 4144 | 39.2 % ± 1.2 | 39.2 % ± 0.9 | 3.164 ± 0.032 | 3568 | 0.0 ± 0.0 |
| `k2_convergido` | 2 | 200000 | 58944 | 59.2 % ± 0.4 | 58.9 % ± 0.4 | 1.441 ± 0.007 | 56976 | 11.9 ± 0.2 |
| `k3_convergido` | 3 | 200000 | 58992 | 76.3 % ± 0.4 | 76.4 % ± 0.8 | 0.907 ± 0.015 | 57168 | 11.6 ± 0.3 |
| `k16_convergido` | 16 | 200000 | 59616 | 80.1 % ± 0.4 | 79.9 % ± 0.4 | 0.875 ± 0.026 | 59664 | 11.3 ± 0.3 |

## Comparación con el laboratorio SNN archivado (paso 6, `reports/arch_lab_step6`)

Contexto 2, 6000 episodios, evaluación en muestra, 5 semillas. **Diferencia importante:** allí cada episodio daba solo una recompensa ±1 (aprendizaje por refuerzo); aquí cada ejemplo da el símbolo correcto (entropía cruzada). Mismo número de ejemplos, mucha más información por ejemplo.

| Arquitectura | Eval en muestra | Operaciones/decisión | Parámetros o sinapsis |
|---|---|---|---|
| Mejor política constante | 21.2 % | — | — |
| `ann_counts` (MLP, refuerzo) | 37.6 % ± 3.3 | 2646 MAC | 2792 |
| `eprop_symmetric` (SNN) | 33.6 % ± 4.3 | 47595 eventos | 14066 |
| `stab_all` (SNN) | 27.4 % ± 10.6 | 47643 eventos | 14066 |

Tiempo total: 271.7 s (un hilo, CPU). Detalle en `results.csv` y `curves.csv`.
