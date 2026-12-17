# Rama SSM, paso 2: SSM selectivo frente a TinyGPT y GRU

Versión v9.1. Archivos:

- `include/drhen/ssm/ssm_lm.hpp`: modelo de lenguaje `SSMLM<T>` (embeddings, bloques SSM con RMSNorm previa y residual, norma final, cabeza). Misma interfaz que TinyGPT y GRU, así que usa el mismo `AdamW`.
- `include/drhen/ssm/selective_ssm.hpp`: el bloque del paso 1. En este paso se cambió `forward`/`backward` para recibir la caché como argumento; las firmas anteriores siguen funcionando.
- `apps/drhen_ssm_bench.cpp`: benchmark (target `drhen_ssm_bench`).
- `tests/ssm_tests.cpp`: 9 pruebas, incluida la del gradiente del modelo completo.
- Resultados: `reports/ssm_bench/` (`summary.md`, `results.csv`, `run.log`).

## Protocolo

- Tareas:
  - **charlm**: modelado de caracteres con el corpus Entreno. Evaluación en Misma (misma gramática) y en Composicional (pares sujeto-verbo y verbo-objeto no vistos en entrenamiento). Ventanas de 32.
  - **copy-d**: se muestran 8 símbolos, luego d tokens de ruido aleatorio, un separador y hay que reproducir los 8 símbolos. Evaluación con decodificación greedy libre, sin teacher forcing.
- Parámetros: se buscó la configuración del SSM (capas, N) más cercana al número de parámetros de TinyGPT en cada tarea. Resultado: el SSM tiene entre 11 % y 16 % menos parámetros que TinyGPT (23.6k–24.6k frente a 26.6k–28k).
- Presupuesto: 2000 pasos, lote 16 (copia) o 32 (charlm), tasa 3e-3 con calentamiento y coseno, AdamW por defecto. **La tasa no se afinó por arquitectura.**
- Semillas: 3. Tiempo total: 3199 s en 2 núcleos.

## Resultados

| Tarea | Arquitectura | Parámetros | Métrica 1 | Métrica 2 |
|---|---|---|---|---|
| charlm | TinyGPT | 27968 | 0.568 ± 0.002 | 0.626 ± 0.013 |
| charlm | SSM | 24592 | 0.565 ± 0.003 | 0.676 ± 0.020 |
| charlm | GRU | 27871 | 0.567 ± 0.002 | 0.616 ± 0.001 |
| copy-4 | TinyGPT | 26624 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| copy-4 | SSM | 23632 | 0.984 ± 0.019 | 0.950 ± 0.057 |
| copy-4 | GRU | 26807 | 0.782 ± 0.038 | 0.450 ± 0.076 |
| copy-16 | TinyGPT | 27008 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| copy-16 | SSM | 23632 | 0.990 ± 0.012 | 0.958 ± 0.049 |
| copy-16 | GRU | 26807 | 0.610 ± 0.023 | 0.205 ± 0.043 |
| copy-48 | TinyGPT | 28032 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| copy-48 | SSM | 23632 | 0.848 ± 0.117 | 0.600 ± 0.282 |
| copy-48 | GRU | 27967 | 0.245 ± 0.053 | 0.002 ± 0.003 |

Métrica 1: charlm = bits por carácter en Misma (menor es mejor); copy = exactitud por símbolo.
Métrica 2: charlm = bits por carácter en Composicional (menor es mejor); copy = exactitud por secuencia completa.

Diferencias pareadas (arquitectura − TinyGPT, misma semilla):

- charlm, SSM: Misma −0.002, −0.004, −0.005; Composicional +0.055, +0.057, +0.038.
- copy-48, SSM: símbolo −0.021, −0.189, −0.246; secuencia −0.080, −0.610, −0.510.

## Lectura

1. **Charlm no separa a las arquitecturas.** A 2000 pasos las tres llegan al mismo nivel (~0.57 bits en Misma). La gramática es muy regular y el modelo alcanza pronto su entropía. Donde sí aparece una diferencia es en Composicional: el SSM es consistentemente peor (+0.04 a +0.06 bits) al enfrentarse a combinaciones no vistas. Es una señal pequeña, en una sola tarea.
2. **En copia, TinyGPT no falla en ningún retardo probado.** El SSM es casi perfecto con retardos 4 y 16. Con retardo 48 baja a 0.85 de exactitud por símbolo, con mucha varianza entre semillas. La GRU falla desde retardo 16. Es coherente con la teoría: un estado de tamaño fijo recuerda peor lo lejano que la atención, que puede consultar cualquier posición. Aquí todavía no se ha medido dónde empieza la caída del SSM, porque el retardo más largo es 48.
3. **Cómo se leyeron los números.** Con tres semillas no hay intervalos de confianza fiables. Lo que sí es robusto en este experimento: TinyGPT resuelve la copia en todos los retardos y el SSM pierde ante retardos largos.

## Cosas que aclarar

- **Un resultado previo descartado.** En la prueba rápida (150 pasos, 1 semilla) el SSM parecía mucho mejor en charlm (0.81 frente a 2.29 bits). Con 2000 pasos esa diferencia desaparece. Comprobé que no hay fuga de información del futuro (cambiar un token no altera las predicciones anteriores). La explicación más probable es que el SSM aprende antes al principio del entrenamiento, no que sea mejor modelo.
- **Limitaciones.** Un solo tamaño de modelo (d = 32, 4 cabezas, P = 8). Tasa sin afinar: el SSM podría necesitar otra. Solo 2000 pasos. Ruido de relleno aleatorio con un vocabulario de 10 símbolos. El SSM tiene menos parámetros, lo que favorece a TinyGPT.
- **Qué significa "SSM" aquí.** Son bloques Mamba-2 simplificados del paso 1 (sin algoritmo por bloques SSD); la recurrencia secuencial es lenta en GPU, así que el tiempo de entrenamiento no es comparable con implementaciones optimizadas.

## Siguiente paso propuesto

Dos preguntas abiertas, ambas medibles con el mismo instrumento:

- ¿Dónde empieza la caída del SSM en copia? Retardos 128 y 256, con una o dos semillas por coste.
- ¿Es la brecha de capacidad o de estructura? Repetir copy-48 con un SSM de más dimensión (d = 64) y con tasa afinada en validación.
