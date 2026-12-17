# Comparación de tamaño de cerebro — navegación

- Episodios de entrenamiento por grupo: **200**
- Semilla: **1**
- Tarea: **navigate**
- Entorno: **8x8**, máximo 60 pasos
- Ventana de curva: **25 episodios**
- Plasticidad estructural: **desactivada** (sin poda ni crecimiento)
- Las semillas del entorno están emparejadas; las redes y estados de aprendizaje son independientes.

## Resultados finales

| Grupo | Ocultas E/I | Neuronas iniciales | Sinapsis iniciales | Éxito | Peligros | Timeouts | Pasos medios | Recompensa media | Primer 80% móvil | Neuronas finales | Sinapsis finales | Tiempo | Memoria estimada | Archivo |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pequeno (small) | 40E / 10I | 82 | 836 | 83.00% | 0.00% | 17.00% | 23.97 | 0.96 | 62 | 82 | 836 | 0.38 s | 65 KiB | 63294 bytes |
| Grande (large) | 240E / 60I | 332 | 16477 | 91.00% | 0.00% | 9.00% | 15.98 | 1.16 | 33 | 332 | 16477 | 1.59 s | 1081 KiB | 1053832 bytes |

## Interpretación y límites

La métrica de convergencia es el primer episodio en que la ventana móvil de 25 episodios alcanza al menos 80% de éxito. Si indica 'No alcanzado', ningún bloque móvil llegó al umbral.

La memoria estimada usa 160 bytes por neurona activa y 64 bytes por sinapsis activa; se informa aparte el tamaño real de cada archivo. El tiempo se midió en el mismo proceso, intercalando ambos grupos por episodio.

**Precaución:** un único par de cerebros y 200 episodios sirven como prueba exploratoria, no como evidencia estadística general. Conviene repetir con varias semillas antes de concluir que un tamaño es superior.

## Resultados pareados

Los dos grupos recorrieron la misma secuencia de escenarios. Por episodio:

| Resultado | Episodios |
|---|---:|
| Ambos tuvieron éxito | 157 |
| Solo el pequeño tuvo éxito | 9 |
| Solo el grande tuvo éxito | 25 |
| Ambos fallaron | 9 |

## Archivos
- `episodes_small.csv` y `episodes_large.csv`: métricas por episodio.
- `learning_curve.csv`: rendimiento por ventanas móviles.
- `size_comparison.csv`: resumen cuantitativo.
- `paired_outcomes.csv`: resultados pareados por escenario.
- `model_small.bin` y `model_large.bin`: cerebros entrenados.
- `experiment_manifest.json`: configuración reproducible.
