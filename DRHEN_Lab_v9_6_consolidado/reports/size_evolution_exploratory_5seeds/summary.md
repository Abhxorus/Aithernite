# Autorregulación del tamaño neuronal — navegación

- Semillas emparejadas: **5** (desde 1)
- Episodios por tamaño y semilla: **200**
- Tarea: **navigate**; entorno 8x8, máximo 60 pasos
- Política: **StructuralFull** (sinaptogénesis, neurogénesis excitatoria, poda sináptica y neuronal)
- Puerta G: **omitida (control diagnóstico)**; umbral 0.45, evaluaciones consecutivas 2
- Ventana G: 20 episodios; intervalo estructural: 512 ticks
- Inactividad para poda: 20000 ticks; edad mínima: 1000 ticks
- Presupuesto adicional: 32 slots neuronales y 1024 sinapsis; coactividad mínima 1.5
- Los tres tamaños usan la misma política y los mismos límites; los escenarios se emparejan por semilla.

## Resumen por tamaño (media ± desviación estándar entre semillas)

| Grupo | Éxito % | Neuronas E ocultas finales | Neuronas activas finales | Nacimientos | Muertes | Sinapsis + | Sinapsis − | Sinapsis finales | Pasos medios | Tiempo medio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pequeño (40E/10I) | 79.20 ± 4.66 | 35.20 ± 2.28 | 77.20 ± 2.28 | 11.60 | 16.40 | 759.80 | 137.40 | 1423.60 | 26.10 | 0.45 s |
| Intermedio (120E/30I) | 88.70 ± 4.67 | 92.40 ± 6.66 | 154.40 ± 6.66 | 14.20 | 41.80 | 547.80 | 1331.60 | 3922.00 | 19.01 | 0.78 s |
| Grande (240E/60I) | 91.10 ± 2.72 | 178.40 ± 7.80 | 270.40 ± 7.80 | 11.60 | 73.20 | 450.40 | 5250.40 | 11653.20 | 16.70 | 1.64 s |

## Interpretación de la hipótesis

La hipótesis de convergencia de tamaño se apoya si el grupo pequeño aumenta su población, el grande la reduce y la distancia entre sus neuronas excitatorias ocultas finales se reduce frente a la distancia inicial. El grupo intermedio sirve como punto de referencia.

No debe concluirse convergencia solo porque dos medias finales sean parecidas: revisar también cada semilla, las neuronas nacidas/muertas, el rendimiento y las sinapsis. Con 200 episodios por corrida, un resultado sin cambios puede significar que la ventana es demasiado corta o que G no autorizó crecimiento; no demuestra que no exista un tamaño óptimo.

## Archivos

- `episodes.csv`: métricas por episodio, población, G y contadores estructurales.
- `learning_curve.csv`: rendimiento y tamaño por ventanas.
- `structural_events.csv`: UID y tick de cada nacimiento, muerte, sinaptogénesis y poda.
- `per_run.csv`: resultados individuales por semilla y tamaño.
- `aggregates.csv`: medias y desviaciones estándar.
- `paired_outcomes.csv`: escenarios donde cada tamaño gana o pierde en exclusiva.
- `models/`: cerebro final de cada semilla/tamaño.
- `experiment_manifest.json`: configuración completa para reproducibilidad.
