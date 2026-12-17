# DRHEN SSM v9.5: retención y generalización temporal

## Alcance

Se evaluó la variante SSM multiescala sin atenuación (`temporal_scale_init=2`), con 28,036 parámetros, 3 capas, d_model=64, 4 cabezas, estado 16 y checkpoint stride 16. No se modificó la arquitectura durante estas pruebas.

## 1. Aprendizaje secuencial: copy-48 → copy-128

Dos semillas completaron 6,000 pasos por fase. Se conservaron los pesos entre fases y se entrenó copy-128 sobre el modelo ya entrenado en copy-48. El optimizador AdamW se reinició entre fases en el benchmark original; por tanto, esta prueba mide retención de pesos, no continuidad del estado del optimizador.

| Semilla | Copy-48 tras fase 1 (símbolo) | Copy-48 tras fase 2 (símbolo) | Copy-48 tras fase 1 (secuencia) | Copy-48 tras fase 2 (secuencia) | Copy-128 tras fase 2 (símbolo) | Copy-128 tras fase 2 (secuencia) |
|---:|---:|---:|---:|---:|---:|---:|
| 101 | 97.44% | 93.69% | 89.50% | 84.50% | 99.19% | 97.50% |
| 102 | 93.13% | 94.06% | 78.50% | 74.50% | 98.63% | 92.50% |
| **Media** | **95.28%** | **93.88%** | **84.00%** | **79.50%** | **98.91%** | **95.00%** |

Retención media de copy-48: pérdida de 1.41 puntos porcentuales por símbolo y 4.50 puntos en secuencias completas. La semilla 102 incluso mejora ligeramente por símbolo. Copy-128 termina con 98.91% de acierto por símbolo y 95.00% de secuencias completas.

## 2. Generalización a retardos no entrenados

Una corrida de semilla 101 entrenada únicamente en copy-48 durante 6,000 pasos se evaluó en distintos retardos:

| Retardo evaluado | Exactitud por símbolo | Secuencias completas |
|---:|---:|---:|
| 48 | 97.44% | 89.50% |
| 128 | 95.63% | 86.50% |
| 256 | 95.19% | 79.50% |
| 512 | 89.31% | 70.50% |
| 1,024 | 66.81% | 27.00% |
| 2,048 | 39.81% | 1.50% |

La capacidad de generalización empieza a degradarse claramente entre 512 y 1,024 tokens. Esto es un límite observado en esta configuración y semilla, no un límite universal de la arquitectura.

## 3. Coste de memoria e inferencia

- Estado recurrente de inferencia: 1,920 floats = 7,680 bytes en FP32, constante respecto a la longitud de contexto medida.
- En la prueba de latencia incremental, ambas inicializaciones se mantuvieron aproximadamente en el rango de 9.6–12.6 μs/token hasta 16,384 tokens. No aparece una penalización estable de inferencia atribuible a la inicialización multiescala.
- La memoria de entrenamiento no es constante: con batch 4 y secuencia de entrada de 64 a 4,112 tokens, la caché de activaciones retenida crece aproximadamente de 1.67 MB a 106.02 MB. La caché de checkpoints recurrentes crece de 120 KiB a 6.05 MiB. El estado de inferencia constante no debe confundirse con la memoria de entrenamiento.

## 4. Limitaciones

- Retención secuencial completada solo para dos semillas y dos tareas relacionadas.
- La prueba de generalización a 2,048 tokens solo tiene una semilla.
- Copy-48 y copy-128 comparten la misma regla; esto no prueba retención frente a interferencia de tareas diferentes.
- El optimizador se reinició entre fases en la prueba completada.
- Se intentó una extensión a copy-256 con estado del optimizador persistente, pero no se completó dentro del presupuesto de ejecución. No se incluyen sus resultados parciales.

## Conclusión

La variante multiescala sin atenuación muestra retención prometedora entre dos retardos: el rendimiento de copy-48 cae poco al aprender copy-128, mientras que copy-128 alcanza alta precisión. Sin embargo, la prueba todavía no demuestra aprendizaje continuo robusto. El siguiente experimento debe introducir una tarea distinta que comparta parte de las representaciones, y luego una tarea de regla diferente, con al menos cinco semillas y evaluación de todas las tareas anteriores después de cada fase.
