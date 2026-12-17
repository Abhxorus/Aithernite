# Autorregulación del tamaño neuronal — navegación

- Semillas emparejadas: **5** (desde 1)
- Episodios por tamaño y semilla: **200**
- Tarea: **navigate**; entorno 8x8, máximo 60 pasos
- Política: **StructuralFull** (sinaptogénesis, neurogénesis excitatoria, poda sináptica y neuronal)
- Puerta G: **activa**; umbral 0.45, evaluaciones consecutivas 2
- Ventana G: 20 episodios; intervalo estructural: 512 ticks
- Inactividad para poda: 20000 ticks; edad mínima: 1000 ticks
- Presupuesto adicional: 32 slots neuronales y 1024 sinapsis; coactividad mínima 1.5
- Los tres tamaños usan la misma política y los mismos límites; los escenarios se emparejan por semilla.

## Resumen por tamaño (media ± desviación estándar entre semillas)

| Grupo | Éxito % | Neuronas E ocultas finales | Neuronas activas finales | Nacimientos | Muertes | Sinapsis + | Sinapsis − | Sinapsis finales | Pasos medios | Tiempo medio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pequeño (40E/10I) | 83.60 ± 5.76 | 35.60 ± 1.95 | 77.60 ± 1.95 | 0.00 | 4.40 | 0.00 | 85.20 | 716.00 | 24.40 | 0.42 s |
| Intermedio (120E/30I) | 89.60 ± 2.10 | 94.20 ± 4.38 | 156.20 ± 4.38 | 0.00 | 25.80 | 0.00 | 1189.60 | 3516.20 | 18.13 | 0.78 s |
| Grande (240E/60I) | 92.30 ± 2.08 | 180.60 ± 5.68 | 272.60 ± 5.68 | 0.00 | 59.40 | 0.00 | 5030.20 | 11423.00 | 15.79 | 1.61 s |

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
