# DRHEN v6 - experimento evolutivo A/B/C/D

Todas las variantes parten de una misma instantánea inicial; mundos con semillas emparejadas por tarea.
Modo de crecimiento: exploratorio (puerta G omitida).

| Grupo | Variante | Éxito | Peligro | Timeout | Episodios hasta 80% | Nacimientos | Muertes | Sinapsis + | Sinapsis - | Neuronas activas | Sinapsis activas | Memoria estimada |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | STDP + dopamina; topología fija (línea base v5) | 85.00% | 10.00% | 5.00% | 53 | 0 | 0 | 0 | 0 | 182 | 4721 | 323 KiB |

### Grupo A
- Modelo: `model_A.bin`
- Tamaño del archivo: 345034 bytes
- Tiempo total aproximado: 0.93 s
| B | STDP + dopamina + poda sináptica y neuronal | 85.31% | 10.00% | 4.69% | 50 | 0 | 6 | 0 | 270 | 176 | 4451 | 305 KiB |

### Grupo B
- Modelo: `model_B.bin`
- Tamaño del archivo: 297586 bytes
- Tiempo total aproximado: 0.98 s
| C | STDP + dopamina + sinaptogénesis y neurogénesis | 83.12% | 10.94% | 5.94% | 58 | 17 | 0 | 530 | 0 | 199 | 5251 | 359 KiB |

### Grupo C
- Modelo: `model_C.bin`
- Tamaño del archivo: 366970 bytes
- Tiempo total aproximado: 1.03 s
| D | STDP + dopamina + crecimiento y poda completos | 83.12% | 11.56% | 5.31% | 55 | 12 | 17 | 672 | 266 | 177 | 5127 | 348 KiB |

### Grupo D
- Modelo: `model_D.bin`
- Tamaño del archivo: 352882 bytes
- Tiempo total aproximado: 1.12 s

## Archivos
- `comparison.csv`: métricas agregadas y coste computacional.
- `retention.csv`: evaluación congelada en cada tarea.
- `episodes_A.csv` ... `episodes_D.csv`: registros por episodio.
- `structural_events_A.csv` ... `structural_events_D.csv`: detalle de cada nacimiento, muerte, sinaptogenesis y poda.
- `model_A.bin` ... `model_D.bin`: cerebros finales DRHN v6.
- `experiment_manifest.json`: semillas, tareas y políticas.

La memoria estimada usa 160 bytes por neurona y 64 bytes por sinapsis activa; el tamaño del archivo guardado se registra por separado.
