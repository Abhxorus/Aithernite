# Rama SSM, paso 1: recurrencia selectiva con forward y backward manuales

Versión v9.0. Archivos:

- `include/drhen/ssm/selective_ssm.hpp`: bloque `SelectiveSSM<T>` (forward, backward, gradientes).
- `tests/ssm_tests.cpp`: 7 pruebas, target `ssm_tests`.

## Qué implementa

Un bloque estilo Mamba-2 con recurrencia secuencial, sin atención, sin softmax y sin caché KV:

1. Proyección de entrada `p = u W_in`, repartida en compuerta `z`, entrada de convolución `r` y paso temporal crudo `dr`.
2. Convolución causal depthwise de kernel K y SiLU, que produce `x`, `B` y `C`.
3. Por cabeza: `dt = softplus(dr + bias)`, decaimiento `a = exp(dt·A)` con `A = -exp(A_log) < 0`.
4. Estado por cabeza `S_t` (P × N): `S_t = a_t S_{t-1} + dt_t · x_t ⊗ B_t`, salida `y_t = S_t C_t + D x_t`.
5. Compuerta `v = y · SiLU(z)`, RMSNorm con ganancia `gamma` y proyección de salida.

El backward se escribe a mano, incluida la recurrencia hacia atrás (BPTT) con `G_t = dL/dS_t = direct_t + a_{t+1} G_{t+1}`.

## Qué se verificó (compilado con g++ 13.3, C++20, sin warnings)

| Prueba | Qué comprueba |
|---|---|
| `gradiente_coincide_con_diferencias_finitas_doble` | Gradientes de todos los parámetros y de la entrada frente a diferencias centrales en doble precisión. Error relativo máximo medido: 1.5e-9. |
| `recurrencia_es_causal` | La salida en t no cambia al modificar entradas posteriores. |
| `decaimiento_en_cero_uno` | `0 < a_t < 1` y `dt_t > 0` en todo el recorrido. |
| `dualidad_forma_matricial_coincide_con_recurrencia` | La recurrencia coincide con `y = (L ∘ C Bᵀ)(dt·x) + D·x`, con `L_ts = ∏ a_k`. Tolerancia 1e-10. |
| `determinismo_misma_semilla` | Misma semilla, misma salida, bit a bit. |
| `float_y_double_coinciden_aproximadamente` | Precisión simple y doble dan resultados cercanos (diferencia < 1e-4). |
| `configuracion_invalida_lanza` | Configuraciones con dimensiones cero se rechazan. |

Control negativo: si se multiplica el gradiente de `A_log` por 0.5, la prueba de gradiente falla con error 2.1e-3. Así se confirma que la prueba detecta errores reales.

Sanitizadores (address y undefined, con `-fno-sanitize-recover`): sin errores.

## Qué no se verificó

- No se ha compilado con MSVC; la compilación se probó con g++ y CMake en Linux. Hay que correr `ssm_tests` en Visual Studio antes de dar el paso por bueno en Windows.
- No hay algoritmo por bloques (SSD). Esa es la parte del paso 3: la recurrencia de este paso es la forma de referencia para comprobarlo.
- No hay modelo completo: falta apilar bloques, residuales, embeddings, pérdida de lenguaje y optimizador.
- Ninguna comparación de rendimiento ni de calidad frente a TinyGPT todavía. Eso es el paso 2.

## Notas sobre la implementación

- Los parámetros se inicializan con el `Rng` de `tiny_gpt.hpp`, así que la inicialización es determinista y portable entre compiladores.
- `dt` se inicializa log-uniforme en [0.001, 0.1] y `A` en [-16, -1], como en la implementación de referencia que revisamos.
- La prueba de dualidad usa `D = 1` (valor de inicialización), por eso reconstruye `x_t` como término de `D`.
