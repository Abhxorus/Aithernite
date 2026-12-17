# Control transformer (TinyGPT) — v8.1

Transformer causal pequeño escrito para D.R.H.E.N. en C++20, solo CPU, sin dependencias:
`include/drhen/tf/tiny_gpt.hpp` (cabecera), pruebas en `tests/tf_tests.cpp`, experimento en
`apps/drhen_tf_nextchar.cpp`. Cierra el pendiente heredado del laboratorio SNN «lectura supervisada por
entropía cruzada para `nextchar`» y da la base para un experto neuronal en CPU del laboratorio de agente.

## Origen

Se analizó `danielblazquez916/mini-gpt-cpp` (sin licencia publicada). **No se copió código**: se escribió una
implementación propia. Del análisis solo se tomaron ideas generales de dominio público en la práctica
(verificar gradientes con diferencias finitas, recorte global de gradiente, saltar pasos con NaN).

## Diseño

| Aspecto | Decisión | Por qué |
|---|---|---|
| Parámetros | Un vector plano con regiones con nombre | AdamW, recorte, NaN, guardado y prueba de gradiente recorren un solo bloque |
| Tipo escalar | Plantilla `TinyGPT<T>` | `float` para entrenar, `double` para verificar el gradiente con tolerancia 1e-5 en **todos** los parámetros |
| Aleatoriedad | splitmix64 + Box-Muller propios | `std::normal_distribution` cambia entre MSVC y g++; así la inicialización es reproducible entre compiladores |
| Arquitectura | Pre-LayerNorm, atención multicabeza causal, MLP GELU, salida sin atar | Estándar tipo GPT-2, pequeño |
| Inicialización | N(0; 0,02), proyecciones residuales escaladas por 1/√(2·capas) | Estabilidad sin ajuste |
| Optimizador | AdamW, sin decay en embeddings/ganancias/sesgos, recorte a norma 1, salto ante NaN/Inf | Evita corromper pesos |
| Generación | Caché KV (`make_cache`, `step`) | Un token cuesta O(capas·D²), no recalcula el prefijo |
| Guardado | `DRTF` v1, float32, verifica forma | Rechaza archivos ajenos o truncados |

Pruebas (10): gradiente analítico = diferencias centrales en doble precisión (todos los parámetros, con
máscara), causalidad, caché KV = forward completo, independencia entre lotes, inicialización determinista con
valor de referencia del generador, guardar/cargar y rechazo de basura, entradas inválidas, AdamW con NaN y
recorte, weight decay selectivo, sobreajuste de una secuencia.

## Resultado del experimento (`reports/tf_nextchar`, 5 semillas, un hilo de CPU)

Corpus `nextchar` (40 000 símbolos, 27 clases). Entrena con el 90 % inicial; «fuera de muestra» = 10 % final.

| Configuración | Fuera de muestra | Techo n-grama (fuera) | Tiempo de entrenamiento |
|---|---|---|---|
| Contexto 2, 6000 ejemplos (igual que SNN), 59 k parámetros | 44,7 % | 59,5 % | 0,3 s |
| Contexto 2, 6000 ejemplos, 4 k parámetros | 39,2 % | 59,5 % | < 0,1 s |
| Contexto 2, 200 k predicciones | 58,9 % | 59,5 % | 12 s |
| Contexto 3, 200 k | 76,4 % | 77,2 % | 12 s |
| Contexto 16, 200 k | 79,9 % (0,88 bits) | 85,4 % (0,90 bits) | 11 s |
| Contexto 16, 1 M (2 semillas, `reports/tf_nextchar_k16_1M`) | 86,0 % (0,45 bits) | 85,4 % (0,90 bits) | 58 s |

SNN del paso 6 (contexto 2, 6000 episodios, en muestra): `eprop_symmetric` 33,6 %, `stab_all` 27,4 %; control
MLP por refuerzo `ann_counts` 37,6 %.

## Lectura honesta

1. Con contexto 2 y 3 el transformer llega casi al techo de la tabla exacta: aprende la tarea, pero no puede
   superarla porque con ese contexto no hay más información.
2. La ventaja frente a las SNN con igual número de ejemplos **no prueba que la arquitectura sea mejor**: aquí
   cada ejemplo trae la respuesta correcta; allí solo ±1. El modelo de 4 k parámetros (39,2 %) queda cerca del
   MLP por refuerzo (37,6 % ± 3,3). Para separar arquitectura de señal de aprendizaje falta entrenar el
   transformer solo con recompensa, o las SNN con entropía cruzada.
3. **[Corregido en v8.2, ver `docs/seq_bench.md`]** Con presupuesto contado en decisiones, corpus independientes y tamaños igualados, el MLP y la GRU logran lo mismo; no es una propiedad del transformer. Texto original: con contexto largo sí aparece algo que la tabla no da: con datos suficientes generaliza fuera de muestra
   mejor que el n-grama con retroceso (86,0 % y la mitad de bits). Con 200 k predicciones aún no.
4. Coste: ≈ 57 000 MAC por decisión (modelo de 59 k parámetros) frente a ≈ 47 600 eventos sinápticos de la SNN,
   con 59 % frente a 34 %. Con un modelo de 4 k parámetros son ≈ 3 600 MAC.
5. Todo en un hilo y sin vectorizar a mano: el entrenamiento completo tarda segundos. Para esta escala **no
   hace falta CUDA**; tendría sentido solo con modelos y corpus mucho mayores.

## Siguientes pasos posibles

- Control justo de la señal: transformer con REINFORCE (solo ±1), mismos 6000 episodios.
- Experto neuronal en CPU para `agent_lab` (sustituir el de n-gramas) usando esta cabecera.
- Paralelizar por lotes con hilos antes de pensar en CUDA.
- Verificar en MSVC (prueba `inicializacion_determinista_y_portable`).
