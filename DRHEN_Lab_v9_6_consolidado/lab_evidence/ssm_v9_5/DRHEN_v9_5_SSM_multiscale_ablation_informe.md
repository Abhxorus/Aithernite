# DRHEN v9.5 - Ablación de la inicialización temporal multiescala

## Objetivo

Separar el efecto de (a) distribuir escalas de memoria nominales por cabeza y (b) atenuar la proyección `dr` al inicio. Se comparan tres configuraciones del mismo SSM de 28,036 parámetros en copy-48:

1. **Base:** inicialización original.
2. **Multiescala + atenuación:** `tau` nominal log-espaciado 4-64 tokens y columnas `W_in` de `dr` multiplicadas por 0.1 al inicio.
3. **Multiescala sin atenuación:** misma inicialización de `A_log` y `dt_bias`, pero deja `W_in` de `dr` exactamente como en la inicialización base.

La ecuación recurrente no cambia. Las variantes 2 y 3 son opciones experimentales; la base sigue siendo el valor predeterminado.

## Protocolo ejecutado

- Tarea: copy-48.
- SSM: 3 capas, d_model=64, 4 cabezas, head_dim=8, estado N=16.
- Parámetros: 28,036 en las tres configuraciones.
- LR: 0.003.
- Checkpoint stride: 16.
- `batch_threads=1`.
- Semillas: 101 y 102 para las corridas principales.
- Evaluación final: 200 secuencias autoregresivas nuevas por corrida.

Por restricciones de tiempo del entorno de ejecución no se pudo completar el protocolo de 5 semillas y 2,000 pasos con el batch original de 16. Para explorar la señal se ejecutaron las tres variantes con **batch=4** a 800 y 1,200 pasos. Esto cambia la dinámica de optimización y por tanto los resultados con batch=4 no deben compararse directamente con la fase A histórica (batch=16). También se ejecutó un smoke de 200 pasos con batch=16 y semilla 101.

## Resultados

### Smoke con batch=16, 200 pasos, semilla 101

| Variante | Exactitud por símbolo | Secuencias completas |
|---|---:|---:|
| Base | 10.75 % | 0 % |
| Multiescala + atenuación | 9.94 % | 0 % |
| Multiescala sin atenuación | 10.25 % | 0 % |

Las tres permanecen en azar al inicio. No permite concluir nada sobre convergencia.

### 800 pasos, batch=4, semillas 101-102

| Variante | S101 | S102 | Media | Secuencias completas |
|---|---:|---:|---:|---:|
| Base | 10.19 % | 11.50 % | 10.84 % | 0 % |
| Multiescala + atenuación | 15.13 % | 10.75 % | 12.94 % | 0 % |
| Multiescala sin atenuación | 20.25 % | 9.25 % | 14.75 % | 0 % |

### 1,200 pasos, batch=4, semillas 101-102

| Variante | S101 | S102 | Media | Secuencias completas |
|---|---:|---:|---:|---:|
| Base | 9.56 % | 9.00 % | 9.28 % | 0 % |
| Multiescala + atenuación | 22.56 % | 14.13 % | 18.34 % | 0 % |
| Multiescala sin atenuación | 25.13 % | 19.88 % | 22.50 % | 0 % |

A 1,200 pasos, ambas variantes multiescala superan a la base en las dos semillas observadas. Sin atenuación obtiene además entre 2.56 y 5.75 puntos porcentuales más que la variante con atenuación. Sin embargo, ninguna variante ha aprendido la tarea suficientemente bien: la exactitud por secuencia completa continúa en 0 %.

## Interpretación

La señal preliminar favorece **multiescala sin atenuación de `dr`**. La atenuación parece reducir la señal de entrada necesaria para descubrir la operación de copia, al menos en este protocolo corto. La distribución temporal por sí sola parece ser la parte prometedora.

Esto sigue siendo evidencia exploratoria, no una demostración de aprendizaje más rápido:

- solo hay dos semillas en los puntos de 800 y 1,200 pasos;
- se utilizó batch=4 por limitación de tiempo, no el batch=16 de la fase A;
- 1,200 pasos todavía están muy lejos de la convergencia observada a 6,000 pasos;
- ninguna corrida produce una secuencia completa correcta;
- no se registró `T50` ni curva de convergencia en estas corridas;
- los resultados de batch=4 no se deben mezclar estadísticamente con las mediciones históricas de batch=16.

**Decisión:** no promover ninguna variante a la arquitectura principal. Mantener la base intacta y conservar las dos multiescala como variantes experimentales. La siguiente evaluación decisiva debe usar batch=16, 5 semillas y al menos 2,000 pasos, idealmente extendiendo a 6,000 pasos si vuelve a no converger. Se debe registrar la primera evaluación sostenida por encima de 50 %, 90 % y 95 %, exactitud por secuencia completa y tiempo real.

## Corrección de implementación

Se añadió el modo `temporal_scale_init=2` y la opción CLI `--ssm-temporal-scales-no-dr-attenuation`.

- modo 0: base;
- modo 1: multiescala + `W_in[dr] *= 0.1`;
- modo 2: multiescala sin atenuación de `W_in[dr]`.

Se agregó `--copy-batch N` al benchmark para permitir lotes de copia configurables. La opción no cambia la configuración por defecto (16).

## Validación de código

- GCC 14.2, C++20, Release `-O3`.
- `ssm_tests`: 17/17 correctas.
- `ssm_step_tests`: 8/8 configuraciones correctas; `step()` coincide con `forward()` en todas, diferencia máxima 0.
- Prueba de gradiente por diferencias finitas: correcta para multiescala sin atenuación.
- `git diff --check`: limpio.
- `git apply --check` sobre árbol limpio v9.4: correcto.

Las corridas incompletas a 1,600 pasos y 800/1,200 pasos con cinco semillas no se incluyen como resultados. Solo se usan las CSV de corridas completadas.

## Reproducción de la comparación completa (batch original=16)

Base:

```bash
./build/drhen_ssm_bench_v2 --out reports/abl_base --no-char --delays 48 --archs s --seeds 5 --seed-start 101 --steps 2000 --lr 0.003 --checkpoint-stride 16 --batch-threads 1 --copy-batch 16 --tag base
```

Multiescala con atenuación:

```bash
./build/drhen_ssm_bench_v2 --out reports/abl_multi_atten --no-char --delays 48 --archs s --seeds 5 --seed-start 101 --steps 2000 --lr 0.003 --checkpoint-stride 16 --batch-threads 1 --copy-batch 16 --tag multi_atten --ssm-temporal-scales
```

Multiescala sin atenuación:

```bash
./build/drhen_ssm_bench_v2 --out reports/abl_multi_no_atten --no-char --delays 48 --archs s --seeds 5 --seed-start 101 --steps 2000 --lr 0.003 --checkpoint-stride 16 --batch-threads 1 --copy-batch 16 --tag multi_no_atten --ssm-temporal-scales-no-dr-attenuation
```

Para estudiar tiempo de aprendizaje se recomienda añadir `--probe 200`, sabiendo que la evaluación intermedia añade coste. Usar el mismo comando, probes y protocolo en las tres variantes.
