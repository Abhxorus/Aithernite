# DRHEN — Informe consolidado del laboratorio

**Corte del informe:** 1 de diciembre de 2026  
**Versión de código incluida:** rama SSM experimental v9.5 (reconstruida y validada)  
**Alcance:** resultados conservados de las líneas SNN, aprendizaje continuo/memoria, CTRNN/ANN, Variante B LIF diferido y SSM selectivo.

---

## 1. Resumen ejecutivo

DRHEN no ha seguido una única arquitectura lineal. El laboratorio ha servido para probar varias hipótesis sobre aprendizaje, memoria, plasticidad, coste de ejecución y transferencia. Los resultados más importantes son:

1. **En la línea SNN, el crédito de recompensa importó más que añadir complejidad neuronal.** El crédito enrutado subió el éxito medio del 83.30 % al 89.42 % en una comparación emparejada de 20 semillas. En cambio, los experimentos de crecimiento y poda cambiaron la topología, pero no demostraron una mejora estable de rendimiento.
2. **El aprendizaje continuo dependió mucho más del sistema de memoria que de la arquitectura MLP/GRU/Transformer.** En el experimento controlado v8.3, el ajuste secuencial sin memoria cayó de 100 % a 5–6 % al aprender una segunda regla. La repetición conservó aproximadamente 99–100 %. La memoria de contraste permitió adaptarse a reglas nuevas sin arrastrar etiquetas antiguas.
3. **La memoria también necesita control de confianza.** Con un 10 % de etiquetas falsas, el contraste ingenuo generó 1,389 cambios de memoria incorrectos sobre 2,661. Exigir tres observaciones coincidentes redujo los cambios falsos a cero en esa prueba.
4. **Con un modelo real, los apuntes externos mejoraron el rendimiento durante el aprendizaje.** Qwen2.5 7B pasó del 40 % al 67 % en el flujo evaluado, una diferencia de +27 puntos porcentuales con IC 95 % [+7, +47]. Los expertos pequeños no mejoraron el resultado en su primera versión; después se arregló su cobertura, pero el cuello de botella pasó a ser que el modelo aplicara las reglas recuperadas.
5. **La Variante B LIF diferida ofrece una aceleración grande en un caso sintético disperso, no en el agente real.** El microbenchmark midió 36.17×, con spikes idénticos. El modelo real `model_a.bin` no era compatible porque tenía homeostasis activa.
6. **La rama SSM logró una base funcional, inferencia incremental exacta y ahorros de memoria con checkpointing.** El checkpoint stride 16 redujo la caché de estado recurrente entre 92.3 % y 93.4 % en los tamaños probados. El paralelismo por lote obtuvo hasta 1.88× con dos workers en el entorno medido.
7. **La inicialización temporal multiescala sin atenuación de `dr` es prometedora, pero aún no está demostrada como una mejora general de aprendizaje.** En pruebas exploratorias cortas superó a la inicialización base, pero ninguna alcanzó secuencias completas correctas. La retención copy-48 → copy-128 con dos semillas fue buena, aunque las tareas están relacionadas y AdamW se reinició entre fases.

La principal conclusión metodológica es que **no basta con que una arquitectura tenga una dinámica interesante o una memoria de estado constante**. Hay que demostrar por separado exactitud, retención, transferencia, estabilidad, coste de entrenamiento y coste de inferencia. El experimento multietapa de cinco tareas diseñado como siguiente paso de la rama SSM sigue pendiente; no se presenta como ejecutado.

---

## 2. Cómo leer este informe

Se distinguen cuatro tipos de evidencia:

- **Resultado medido:** procede de una ejecución completa registrada en informe o CSV.
- **Prueba de corrección:** confirma equivalencia funcional, gradientes o ausencia de regresiones, pero no demuestra calidad de aprendizaje.
- **Smoke test:** confirma que el programa compila, arranca y recorre el camino de ejecución; no demuestra convergencia.
- **Hipótesis o siguiente experimento:** propuesta que todavía no tiene datos completos.

Las métricas de SNN, CTRNN, ANN, Qwen y SSM pertenecen a modelos, tareas y protocolos distintos. No deben combinarse en un promedio único ni usarse para afirmar que una familia es globalmente superior a otra.

Las ejecuciones históricas se realizaron principalmente en Linux con GCC. La última copia SSM de este paquete también se compiló y probó en Linux/GCC 14.2. **No se certifica aquí una compilación MSVC/Visual Studio ni una ejecución CUDA/GPU.**

---

## 3. Línea SNN: red de pulsos, crédito y plasticidad estructural

### 3.1 Línea base y calibración

El núcleo SNN histórico usa neuronas LIF/ALIF, sinapsis excitatorias e inhibitorias, STDP, trazas de elegibilidad moduladas por dopamina, homeostasis y un agente de tareas. La unidad temporal del simulador es un tick de 1 ms simulado.

En la línea base histórica, un cerebro de unas 182 neuronas y 4,700 sinapsis obtuvo entre 48 % y 92 % de éxito según semilla, con media cercana a 73 % en diez semillas. El azar rondaba el 18 %. El archivo cerebral ocupaba alrededor de 125 KB y el motor alcanzaba aproximadamente 200,000 ticks/s en un hilo.

Se probó la autocalibración de la tasa de disparo para reducir la variación entre semillas:

| Configuración | Éxito medio | Peor semilla |
|---|---:|---:|
| Umbral clásico | 46 % | 30 % |
| Control de tasa, objetivo 2/3 Hz | 79 % | 58 % |
| Control de tasa, objetivo 5 Hz | 83 % | 77 % |
| Regla proporcional alternativa, objetivos 4–10 Hz | 83–85 % | 68–79 % |

La configuración objetivo de 5 Hz mantuvo 83 % de media y 77 % en la peor semilla cuando se extendió a 40 semillas no usadas para ajustar el valor. La lección fue que una frecuencia de disparo demasiado baja deja muy pocas señales por ventana y vuelve ruidoso el aprendizaje.

### 3.2 Asignación de crédito por acción

Se comparó el modulador global histórico con una variante que enruta la recompensa a las salidas relacionadas con la acción elegida. La variante enrutada asigna crédito completo al grupo de salida ganador, cero a los grupos no elegidos y una fracción estimada a neuronas ocultas según sus conexiones excitatorias hacia el grupo seleccionado.

**20 semillas emparejadas, 1,500 episodios por semilla, últimos 300 episodios evaluados:**

| Variante | Éxito medio | Mínimo | Máximo |
|---|---:|---:|---:|
| Crédito global | 83.30 % | 77.00 % | 87.00 % |
| Global + consumir elegibilidad | 84.65 % | 78.67 % | 90.67 % |
| **Crédito enrutado** | **89.42 %** | **85.67 %** | **93.00 %** |

En comparación pareada, el crédito enrutado ganó en las 20 semillas frente al crédito global: mejora media de +6.12 puntos, IC 95 % [+5.06, +7.18]. Frente al control global que consume elegibilidad, la mejora fue +4.77 puntos, IC 95 % [+3.16, +6.37]. Consumir elegibilidad por sí solo aportó +1.35 puntos, con intervalo [−0.47, +3.17], por lo que ese efecto aislado no quedó demostrado.

En una prueba más pequeña con cinco semillas y cuatro estaciones de reglas, el crédito enrutado obtuvo 87.8 %, 83.0 %, 86.4 % y 85.8 %; fue mejor en tres de las cuatro estaciones, pero esa muestra no demuestra superioridad universal ante cambios de reglas.

**Conclusión:** la atribución de recompensa fue un cuello de botella más claro que la complejidad de la topología. El enrutamiento del crédito sí produjo una mejora estadística en el protocolo principal.

### 3.3 Retardos sinápticos y laboratorio de arquitecturas

La versión DRHN v7 añadió retardos de transmisión por sinapsis de 1 a 255 ticks y guardó los spikes en tránsito. Con todos los retardos en 1, la dinámica coincidió con la versión anterior mediante huellas de spikes y pruebas del laboratorio.

El laboratorio de arquitectura comparó codificadores, redes, retardos y decodificadores con las mismas tareas y semillas: `baseline`, `binary_pulse`, `temporal_pulse`, `delays_only`, `first_spike_only` y controles ANN/MLP que reciben las mismas entradas. Se estudiaron tareas de habilidad, lógica y temporales.

Resultados principales documentados:

- `first_spike_only` empeoró significativamente en 8 de 12 tareas medidas.
- `temporal_pulse` empeoró el rendimiento en todas las tareas de esa comparación.
- Los retardos aleatorios fijos no mostraron una mejora significativa.
- La codificación binaria ayudó en algunas tareas lógicas (por ejemplo, XOR, XOR+AND y OR), pero perjudicó NOT y fue más sensible a la pérdida de pulsos.
- El rendimiento en tareas temporales confirmó que los estímulos temporales podían ser representados, pero la señal de aprendizaje y el decodificador siguieron siendo problemas importantes.

Se probaron variantes de lectura entrenada, estabilización y e-prop. La mayor parte del rendimiento venía del reservorio y de la lectura; e-prop con recompensa no superó el piso, y la variante supervisada ayudó solo en `xor_and`. En `nextchar`, con 27 acciones y recompensa ±1, el mejor resultado fue 37.6 % frente a un techo de n-grama de orden 2 de 60.1 %. Quedó pendiente aplicar entropía cruzada supervisada directamente a las SNN.

### 3.4 Crecimiento y poda

El experimento A/B/C/D comparó topología fija, solo poda, solo crecimiento y crecimiento más poda, partiendo de redes y semillas de mundo emparejadas. El laboratorio incorporó registros de cada nacimiento, muerte, conexión creada y conexión podada.

La prueba de autorregulación de tamaño con tres tamaños y cinco semillas mostró que la puerta conservadora G no autorizó crecimiento en las corridas observadas. En el control exploratorio sin G hubo nacimientos y podas, pero la poda superó a los nacimientos y no apareció convergencia a una población común. En una prueba diagnóstica, la topología cambió de forma visible, pero esos cambios no demostraron una mejora clara de éxito.

La arquitectura evolutiva queda **en pausa, no descartada**. No se ha demostrado que el crecimiento estructural mejore el rendimiento de estas tareas; tampoco se ha descartado que pueda ser útil con una señal de especialización más adecuada.

### 3.5 Coste de simulación por eventos

El motor `FrozenEventNet` fue entre 4.4× y 7.3× más rápido que la simulación densa. Aun así, la SNN siguió siendo entre 25× y 45× más lenta que el control más pequeño en `xor_and`, y entre 20× y 40× más lenta en las tareas temporales. La hipótesis de que saltarse multiplicaciones convertiría automáticamente la SNN en una opción CPU más barata quedó refutada para esos bancos de prueba. Una ventaja más amplia requeriría hardware que explote directamente la dispersión de eventos, no evaluado en estos experimentos.

---

## 4. Aprendizaje continuo y memoria externa (v8.3–v8.9)

### 4.1 Prueba controlada de retención y cambio de reglas (v8.3)

Se construyó un mundo de puertas con color, forma y contexto. Dos tareas usan los mismos símbolos, pero reglas diferentes; ciertas combinaciones se reservan para comprobar si la red aprendió una regla factorizada y no una tabla. La secuencia experimental fue A → B → evaluación de A sin reentrenar → A' con dos colores cambiados.

Se compararon MLP, GRU y TinyGPT de aproximadamente 27,000 parámetros, usando diez semillas, con cuatro políticas: ajuste secuencial, repetición de ejemplos, repetición con contraste y tabla externa.

| Medida | Tabla externa | Secuencial sin memoria | Repetición | Repetición con contraste |
|---|---:|---:|---:|---:|
| Ejemplos hasta 90 % en A, mediana | 256 | 750–1,760 | 750–1,260 | 750–1,260 |
| A después de aprender B | 100 % en casos conocidos | **5–6 %** | 99–100 % | 98–100 % |
| Ejemplos para adaptarse a A' | 256 | 752 | 1,000–2,500 | **512** |
| Cambio generalizado a combinaciones no vistas | 10 % | 86–89 % | 54–72 % | 70–87 % |
| B al final | 100 % en casos conocidos | **7–16 %** | 97–99 % | 99–100 % |

El resultado demuestra olvido catastrófico en el ajuste secuencial sin memoria y retención muy alta con repetición. La tabla externa resuelve instantáneamente situaciones conocidas pero casi no generaliza; la red generaliza, pero puede olvidar. La repetición con contraste combina mejor ambos comportamientos: la etiqueta nueva sustituye los ejemplos anteriores de esa misma situación y el sistema se adapta a A' en una mediana de 512 ejemplos, frente a 752 del ajuste secuencial.

La arquitectura importó menos que la política de memoria para estas pruebas. MLP y GRU rindieron de forma parecida; TinyGPT tardó algo más y generalizó peor en parte del conjunto. El cambio de regla alteró una fracción grande de parámetros, lo que motivó investigar mecanismos explícitos de adaptadores, máscaras y expertos.

### 4.2 Estrés de memoria: ruido, reversiones y contexto (v8.4)

Se añadieron tres escenarios: reglas que cambian varias veces y luego revierten; 10 % de etiquetas falsas; y cambios que afectan a un solo contexto aunque otro contexto comparta la regla inicial. Diez semillas, MLP y GRU.

Con ruido del 10 %, la memoria de contraste ingenua hizo 1,389 cambios falsos de 2,661 cambios totales. El sistema completo rindió peor que la red sola en ese escenario. Una política de confianza que exige tres observaciones nuevas coincidentes produjo cero cambios falsos en las pruebas medidas y mantuvo 100 % de retención/adaptación en el escenario de ruido. La memoria versionada también produjo cero cambios falsos en esa muestra.

En el escenario de contexto, sin memoria el cambio de la regla del castillo se filtró a la cueva y el acierto cayó a 1 %. Con políticas de memoria que mantenían las situaciones por contexto, ambos entornos conservaron el comportamiento correcto.

**Conclusión:** la memoria externa no debe actualizarse con cualquier observación aislada. La confirmación de cambios y el contexto son requisitos de seguridad funcional, no adornos.

### 4.3 Identidad de situaciones y regulador contextual (v8.5–v8.7)

La memoria dejó de recibir un identificador directo de situación y tuvo que reconocerla con atributos que cambiaban y contenían distractores. La similitud cruda de atributos falló; la representación aprendida alcanzó aproximadamente 99 % en el experimento, y el ponderado de atributos por relevancia llegó al 100 % en el mundo sintético evaluado.

Después se probó que una característica inicialmente irrelevante (iluminación) podía volverse relevante de manera global, local o para un color. Un regulador que divide recuerdos solo cuando entran en contradicción obtuvo entre 89 % y 94 % en situaciones cambiadas, frente a 50 % con relevancia fija. El control también descubrió una debilidad: un sensor que miente siempre de la misma forma puede provocar divisiones innecesarias; el regulador no puede distinguir por sí solo una mentira sistemática de un cambio real del mundo.

### 4.4 Modelo real Qwen2.5 7B y memoria de apuntes (v8.8–v8.9)

Se conectó el laboratorio a Qwen2.5 7B en una portátil con RTX 4060 de 8 GB. Se midieron aproximadamente 46 tokens/s. La primera integración encontró y corrigió ocho errores del laboratorio que solo aparecían con un modelo real (codificación Windows, medición de carga, parsing de respuesta, enunciados incompletos, deduplicación, diagnóstico de errores, entre otros).

En tres semillas y 48 tareas por condición, los apuntes externos sin modificar los pesos elevaron el éxito del flujo de aprendizaje del 40 % al 67 %: +27 puntos porcentuales, IC 95 % [+7, +47]. Esta fue la señal más clara de utilidad práctica de memoria externa con un LLM real.

La primera versión de expertos pequeños obtuvo 57 % y no superó a los apuntes. La auditoría encontró un problema de diseño: consulta demasiado general y fidelidad aproximada del 48 %. En v8.9 se rediseñó la memoria por regla, se añadieron confirmaciones y se midió cobertura. La cobertura fue 98 % sobre reglas de tareas pasadas y 72–88 % dejando fuera el componente propio. Aun así, los expertos v2 no superaron de forma demostrable a los apuntes en esa ejecución. Al combinar dos ejecuciones, la mejora de apuntes frente a no usar memoria fue +18 puntos, IC 95 % [+3, +33].

El hallazgo más importante de v8.9 fue que el 56 % de las reglas que seguían fallando ya estaban presentes en la memoria entregada al modelo. El cuello de botella pasó de recuperación de memoria a aplicación/verificación de reglas. Añadir más memoria no basta si el modelo no comprueba que la está cumpliendo.

---

## 5. Rama CTRNN y controles ANN (v0.4–v0.6)

Esta rama separa una red recurrente continua de las SNN y de los SSM. Se midieron selección de subredes, retención, adaptación a tareas secuenciales y un control ANN pequeño.

### 5.1 Suite de selección y retención v0.4

La suite comparó siete métodos en 30 réplicas: selección por actividad PCA, causal PCA, funcional PCA, selección aleatoria de 12 neuronas, todas las 32, ajuste fino compartido y entrenamiento desde cero. Se midió tarea B limpia, retención de A y robustez con ruido.

**Medias al epoch 40 (30 réplicas):**

| Método | B limpia | Retención A | B con ruido 0.05 | B con ruido 0.15 |
|---|---:|---:|---:|---:|
| PCA actividad | 90.22 % | 98.00 % | 90.22 % | 86.44 % |
| PCA causal | 90.37 % | 94.67 % | 89.63 % | 86.44 % |
| PCA funcional | 91.56 % | 96.89 % | 90.59 % | 87.63 % |
| Aleatoria 12 | 92.59 % | 98.89 % | 92.07 % | 88.37 % |
| Todas 32 | **97.33 %** | **100 %** | **96.81 %** | **91.93 %** |
| Ajuste fino compartido | 96.00 % | 100 % | 95.19 % | 90.37 % |
| Desde cero | 94.89 % | 100 % | 95.33 % | 91.11 % |

La selección de subconjuntos no superó de forma consistente a usar todas las unidades o a los controles de ajuste. La selección PCA añade 12 neuronas y 192 sinapsis; el método `all_32` añade 12 neuronas y 352 sinapsis. La métrica de retención depende del mundo sintético y no demuestra por sí sola modularidad semántica.

### 5.2 Aprendizaje secuencial de habilidades v0.6

El benchmark contiene 900 registros, diez semillas, cuatro tareas ordenadas (`navigate`, `avoid`, `moving_hazard`, `collect_return`) y nueve métodos, incluidos controles `teacher_oracle` y `ann_mlp_8x32x4`. Al final de la secuencia, medias de éxito por tarea:

| Tarea evaluada | Mejor CTRNN entre métodos comparados | ANN MLP pequeño | Teacher oracle |
|---|---:|---:|---:|
| Navigate | 100 % | 100 % | 100 % |
| Avoid | 92.5 % (aleatoria 12) | **96.0 %** | 100 % |
| Moving hazard | 95.5 % (empate de PCA funcional / ANN) | 95.5 % | 100 % |
| Collect return | 90.5 % (aleatoria 12) | **91.0 %** | 100 % |

El control ANN MLP tenía 420 parámetros y registró alrededor de 28.7 ms de entrenamiento acumulado en la fila final; los métodos recurrentes registraron aproximadamente 3.3–3.4 s en ese mismo registro. Son implementaciones y presupuestos de entrenamiento distintos, por lo que el tiempo no es una comparación de eficiencia perfectamente aislada. Lo que sí enseña el control es que la recurrencia continua y la selección de subredes no son automáticamente necesarias para obtener buen rendimiento en tareas cortas.

---

## 6. Variante B: actualización diferida de neuronas LIF

La Variante B explora saltarse la integración de neuronas silenciosas. Solo se activa en redes donde todas las neuronas vivas no-Input son LIF puras, sin homeostasis ni ruido, y con plasticidad apagada. Mantiene una lista de neuronas que recibieron eventos y actualiza de forma analítica el decaimiento de voltaje y el período refractario al volver a activarlas. Si se solicita aprendizaje o aparece una neurona incompatible, sincroniza estados y vuelve al camino convencional.

**Microbenchmark sintético:** 8 entradas, 120 neuronas ocultas LIF, 4 salidas, conectividad dispersa fija, entrada determinista cada 13 ticks, 50,000 ticks, cinco repeticiones, GCC 14.2 Release.

| Modo | Mediana ns/tick | Integraciones neuronales | Spikes totales |
|---|---:|---:|---:|
| Control | 2,633.86 | 6,200,000 | 76,936 |
| LIF diferido | 72.82 | 73,089 | 76,936 |

La aceleración mediana fue 36.17×, evitando 98.82 % de las integraciones. Se verificó igualdad de conjuntos de spikes por tick y potenciales finales tras `flush_lazy_lif_states()`.

**Límite crucial:** `model_a.bin` (182 neuronas) no era elegible porque tenía homeostasis activa en la neurona 8. No se modificó el modelo para forzar compatibilidad. La suite rápida pasó 8/8 pruebas, pero `learning_tests` superó el límite de ejecución de aquella sesión y no quedó certificado. La Variante B es prometedora para redes LIF estrictas y actividad dispersa, pero todavía no tiene una prueba válida de aceleración sobre un agente DRHEN real.

---

## 7. Rama SSM selectiva (v9.0–v9.5)

### 7.1 v9.0: bloque SSM de referencia

Se implementó un bloque de espacio de estados selectivo inspirado en Mamba. No usa atención ni caché KV. La entrada se proyecta en compuerta, señal convolucional y paso temporal; una convolución causal depthwise produce `x`, `B` y `C`; cada cabeza actualiza su estado mediante:

\[
S_t = a_t S_{t-1} + \Delta t_t\,x_t \otimes B_t,
\qquad y_t = S_t C_t + D x_t.
\]

El decaimiento se parametriza con `A = -exp(A_log)` y `a_t = exp(\Delta t_t A)`. El backward se implementó manualmente mediante BPTT. Las siete pruebas originales cubrieron gradientes por diferencias finitas en doble precisión (error relativo máximo 1.5e-9), causalidad, estabilidad de `dt` y `a`, dualidad de la recurrencia, determinismo, proximidad float/double y rechazo de configuraciones inválidas. Address/undefined sanitizers no detectaron errores en esa validación.

### 7.2 v9.1: SSM frente a TinyGPT y GRU

Se construyó un modelo de lenguaje pequeño completo (embeddings, bloques SSM, residuales, RMSNorm, cabeza y AdamW) y se comparó con TinyGPT y GRU. Se usaron tres semillas, 2,000 pasos, batch 16 para copia y 32 para lenguaje, y LR fija 3e-3 sin afinar por arquitectura. El SSM tenía aproximadamente 11–16 % menos parámetros que TinyGPT en las configuraciones comparadas.

| Tarea | Arquitectura | Parámetros | Métrica 1 | Métrica 2 |
|---|---|---:|---:|---:|
| charlm | TinyGPT | 27,968 | 0.568 bits/char | 0.626 composicional |
| charlm | SSM | 24,592 | 0.565 | 0.676 |
| charlm | GRU | 27,871 | 0.567 | 0.616 |
| copy-4 | TinyGPT | 26,624 | 100 % símbolo | 100 % secuencia |
| copy-4 | SSM | 23,632 | 98.4 % | 95.0 % |
| copy-4 | GRU | 26,807 | 78.2 % | 45.0 % |
| copy-16 | TinyGPT | 27,008 | 100 % | 100 % |
| copy-16 | SSM | 23,632 | 99.0 % | 95.8 % |
| copy-16 | GRU | 26,807 | 61.0 % | 20.5 % |
| copy-48 | TinyGPT | 28,032 | 100 % | 100 % |
| copy-48 | SSM | 23,632 | 84.8 % | 60.0 % |
| copy-48 | GRU | 27,967 | 24.5 % | 0.2 % |

En charlm, las tres arquitecturas quedaron cerca en la gramática conocida; el SSM fue algo peor en composicional. En copia, TinyGPT resolvió todos los retardos probados; el SSM fue casi perfecto en 4 y 16, pero cayó en 48; la GRU cayó mucho antes. Esto motivó estudiar el coste de la memoria larga y la inferencia incremental.

Una prueba rápida previa de 150 pasos había hecho parecer que el SSM dominaba en charlm; al extender a 2,000 pasos, esa ventaja desapareció. Se descartó el resultado corto como prueba de superioridad.

### 7.3 v9.2: inferencia incremental

Se añadió `State`, `make_state()` y `step()` para el bloque y el modelo completo. La prueba comparó `step()` token por token con `forward()` en seis configuraciones: diferencia máxima cero en doble precisión. Un control negativo con un token alterado detectó correctamente la discrepancia.

Los benchmarks históricos midieron alrededor de 13–14 μs/token para el SSM hasta 4,096 tokens, con estado recurrente de 1,920 floats. La KV cache de TinyGPT creció con el contexto. Las comparaciones de latencia deben interpretarse con cuidado: las configuraciones históricas de TinyGPT podían tener más parámetros que el SSM.

### 7.4 v9.3: checkpointing y scan SSD-style

Se añadieron dos rutas opt-in:

- **Checkpointing:** conserva el estado recurrente cada cierto número de tokens y lo reconstruye durante backward.
- **SSD por bloques:** usa la forma dual de la recurrencia dentro de chunks. Es una implementación escalar de referencia en CPU; no es un kernel Mamba-2/Flash optimizado con GEMM o tensor cores.

Con checkpoint stride 16, las cachés retenidas quedaron así:

| Tarea | Longitud | Caché de activaciones, completa → checkpoint | Caché de estado, completa → checkpoint |
|---|---:|---:|---:|
| copy-48 | 64 | 12,300 → 6,540 KiB (−46.8 %) | 6,240 → 480 KiB (−92.3 %) |
| copy-128 | 144 | 27,555 → 14,595 KiB (−47.0 %) | 13,920 → 960 KiB (−93.1 %) |
| copy-256 | 272 | 51,963 → 27,483 KiB (−47.1 %) | 26,208 → 1,728 KiB (−93.4 %) |

Estas cifras son capacidades de buffers retenidos, no RSS total del proceso. En tiempo de forward+backward, checkpoint stride 16 fue cercano al baseline en longitudes 64 y 144, y 12.7 % más lento a longitud 272. La ventaja demostrada fue memoria, no una aceleración universal.

El SSD escalar fue entre aproximadamente 4 % y 21 % más lento que el scan secuencial en las pruebas de CPU. Se conserva como prototipo matemático verificable, pero no se recomienda para entrenamiento hasta tener kernels matriciales/SIMD/GPU optimizados.

### 7.5 v9.4: buffers reutilizables y paralelismo de batch

Se conservaron buffers temporales entre iteraciones y se añadió `batch_threads`, por defecto 1. Cada worker procesa secuencias independientes del lote con copias privadas de bloques/buffers/gradientes, y después se agregan gradientes.

En batch 16 y checkpoint stride 16, las medianas de tiempo por actualización fueron:

| Longitud | 1 worker | 2 workers | 3 workers | Speedup con 2 |
|---:|---:|---:|---:|---:|
| 64 | 39.904 ms | 25.983 ms | 26.555 ms | 1.54× |
| 144 | 99.823 ms | 53.047 ms | 66.128 ms | 1.88× |

Dos workers fueron lo mejor en el entorno medido; tres no mejoraron consistentemente. El paralelismo reduce el tiempo por actualización, pero no demuestra una reducción del número de actualizaciones necesarias para aprender. También aumenta memoria auxiliar y no acelera una sola secuencia.

Durante la auditoría se corrigió un benchmark de kernels que ejecutaba backward dos veces por repetición. Los tiempos anteriores afectados por ese error no deben mezclarse con esta medición corregida.

### 7.6 v9.5: inicialización temporal multiescala

Se mantuvo el mismo modelo (28,036 parámetros; 3 capas; `d_model=64`; 4 cabezas; `head_dim=8`; estado 16; convolución 3) y se compararon tres inicializaciones:

- **Base:** inicialización temporal original.
- **Multiescala con atenuación:** escalas nominales log-espaciadas de 4–64 tokens y columnas de `W_in` para `dr` multiplicadas por 0.1 al inicio.
- **Multiescala sin atenuación:** misma distribución temporal, sin reducir la proyección de `dr`.

La ecuación recurrente no cambió. Los modos experimentales se activan por flag; la base permanece como comportamiento predeterminado.

**Smoke original con batch 16, 200 pasos, semilla 101:** base 10.75 %, multiescala con atenuación 9.94 %, multiescala sin atenuación 10.25 %; todas 0 % de secuencias completas.

**800 pasos, batch 4, dos semillas:**

| Variante | Media por símbolo | Secuencia completa |
|---|---:|---:|
| Base | 10.84 % | 0 % |
| Multiescala con atenuación | 12.94 % | 0 % |
| Multiescala sin atenuación | **14.75 %** | 0 % |

**1,200 pasos, batch 4, dos semillas:**

| Variante | Media por símbolo | Secuencia completa |
|---|---:|---:|
| Base | 9.28 % | 0 % |
| Multiescala con atenuación | 18.34 % | 0 % |
| Multiescala sin atenuación | **22.50 %** | 0 % |

La señal favoreció la inicialización multiescala, especialmente sin atenuación de `dr`, pero ninguna corrida aprendió la tarea de forma útil a esos pasos. Además, el batch 4 no debe mezclarse con los resultados históricos de batch 16. La ablación completa planificada con cinco semillas y 2,000 pasos no se terminó en esa fase.

### 7.7 v9.5: retención copy-48 → copy-128

Dos semillas entrenaron copy-48 durante 6,000 pasos y luego copy-128 durante otros 6,000, conservando los pesos. AdamW se reinició entre fases, por lo que se midió retención de pesos y no continuidad del optimizador.

| Métrica | Antes de aprender copy-128 | Después de aprender copy-128 |
|---|---:|---:|
| Copy-48, exactitud por símbolo | 95.28 % | 93.88 % |
| Copy-48, secuencia completa | 84.00 % | 79.50 % |
| Copy-128, exactitud por símbolo | 93.56 % | 98.91 % |
| Copy-128, secuencia completa | 80.75 % | 95.00 % |

La pérdida media de copy-48 fue 1.41 puntos por símbolo y 4.50 puntos por secuencia completa. La semilla 102 incluso mejoró algo en exactitud por símbolo. Es una señal positiva, pero solo se probaron dos tareas de copia con la misma regla y dos semillas; no es evidencia suficiente de aprendizaje continuo general.

### 7.8 Generalización temporal de copy-48

El modelo se entrenó en retardo 48 y se probó sin entrenamiento adicional en retardos más largos. Promedios de las semillas disponibles:

| Retardo evaluado | Semillas | Exactitud por símbolo | Secuencias completas |
|---:|---:|---:|---:|
| 48 | 3 | 95.21 % | 83.33 % |
| 128 | 3 | 91.23 % | 76.33 % |
| 256 | 3 | 79.81 % | 53.00 % |
| 512 | 3 | 67.42 % | 45.67 % |
| 1,024 | 3 | 50.58 % | 19.67 % |
| 2,048 | 2 | 37.44 % | 0.75 % |

La desviación entre semillas crece notablemente desde 256 tokens. La degradación es clara como tendencia, pero no debe presentarse como un límite fijo de la arquitectura.

### 7.9 Memoria de entrenamiento e inferencia

El estado recurrente de inferencia tiene 1,920 floats, es decir, 7,680 bytes en FP32. En el benchmark de inferencia incremental, las dos inicializaciones SSM estuvieron aproximadamente entre 9.6 y 12.6 μs/token hasta 16,384 tokens, sin una ventaja de latencia sostenida y clara para multiescala.

La caché de entrenamiento, en cambio, sí crece con longitud: en batch 4 pasó de alrededor de 1.67 MB con entrada de 64 tokens a 106.02 MB con entrada de 4,112 tokens en el registro histórico. La caché checkpoint creció de 120 KiB a unos 6.05 MiB. **Estado de inferencia constante no significa memoria de entrenamiento constante.**

### 7.10 Experimento multietapa de cinco tareas: diseñado, no ejecutado

El siguiente diseño acordado es:

1. Copy-48.
2. Copy-128.
3. Copia inversa.
4. Asociación entre símbolos.
5. Recuperación de una secuencia tras distractores.

La propuesta fija el mismo presupuesto de parámetros, compara SSM base frente a multiescala sin atenuación, usa cinco semillas (101–105), entrena cada fase y reevalúa todas las tareas anteriores. Se propuso mantener vivo el mismo AdamW entre fases para evitar reiniciar sus momentos.

**Estado a la fecha de corte:** no se completó la implementación ni la ejecución de este benchmark. La copia actual contiene el modelo, herramientas, modos de inicialización y pruebas, pero no incluye un ejecutable multietapa validado ni resultados de esas cinco tareas.

---

## 8. Estado del último código incluido y validación reproducible

La copia incluida se reconstruyó desde la base v9.1, se actualizó con el overlay v9.2 y se aplicaron en orden los parches v9.3, v9.4 y v9.5. Cada parche pasó `patch --dry-run -p1` antes de aplicarse. El parche incremental v9.5.1 no se aplicó de nuevo porque los cambios de modo/CLI relevantes ya estaban presentes en el árbol v9.5 reconstruido; el manifiesto describe esa decisión.

### Validación realizada en esta reconstrucción

- Sistema: Linux x86_64, GCC 14.2, C++20, CMake, Release.
- `drhen_ssm_bench_v2`: compilación correcta.
- `ssm_tests`: 17/17 pruebas correctas.
- `ssm_step_tests`: 8/8 configuraciones correctas; `step()` coincide con `forward()` con diferencia máxima `0.000e+00`.
- CTest filtrado a ambos targets: 2/2 pasados.
- Smoke actual: 150 pasos, una semilla, batch 2, tarea copy-4, modo multiescala sin atenuación; 12.31 % de acierto por símbolo y 0 % de secuencias completas. Solo demuestra integración y arranque; no aprendizaje.

### Limitaciones de esta validación

- No se compiló con MSVC ni se abrió el proyecto en Visual Studio en esta sesión.
- No se usó CUDA, GPU ni BLAS para el scan SSM.
- No se completó el benchmark de cinco semillas y cinco tareas.
- No se debe tomar el smoke de 150 pasos como rendimiento final.

### Reproducción de la compilación actual

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DDRHEN_BUILD_VISUALIZER=OFF
cmake --build build --target drhen_ssm_bench_v2 ssm_tests ssm_step_tests -j2
ctest --test-dir build -R '^(ssm_tests|ssm_step_tests)$' --output-on-failure
```

Smoke de integración incluido en la evidencia:

```bash
./build/drhen_ssm_bench_v2 --rapido --no-char --delays 4 --archs s \
  --out reports/smoke_current --ssm-temporal-scales-no-dr-attenuation --copy-batch 2
```

Para comparar las tres inicializaciones en una evaluación seria, usar idénticos pasos, batch, semillas, `checkpoint_stride`, workers y probes. No comparar corridas con batch 4 frente a batch 16 como si fueran una misma distribución experimental.

---

## 9. Conclusiones y decisiones técnicas

### Decisiones respaldadas por resultados

- Mantener el crédito enrutado como baseline SNN: su mejora fue medida en 20 semillas emparejadas.
- Mantener pausada la plasticidad estructural compleja hasta que una ablation demuestre beneficios de aprendizaje, no solo cambios de topología.
- En sistemas con memoria externa, exigir confirmación y versionado/contexto antes de sustituir reglas.
- Para el SSM CPU actual, conservar checkpointing como opción útil de memoria; dejar SSD escalar apagado por defecto.
- Dejar `batch_threads=1` por defecto y probar 2 workers en la máquina de destino; el resultado de 1.88× pertenece al entorno de medición, no es garantía portátil.
- Conservar las inicializaciones multiescala como variantes experimentales. No reemplazar todavía el modo base.
- No afirmar que la arquitectura SSM ya resuelve aprendizaje continuo general. El siguiente experimento debe incluir tareas con reglas distintas y retención entre todas ellas.

### Preguntas abiertas

1. ¿La distribución temporal multiescala acelera el aprendizaje hasta 50 %, 90 % y 95 % con batch 16 y cinco semillas, o solo mejora señales tempranas en batch pequeño?
2. ¿Se conserva esa ventaja al introducir tareas diferentes (reversa, asociación y recuperación con distractores)?
3. ¿Qué parte de la caída a retardos largos se debe a capacidad de estado, inicialización, optimización o procedimiento de entrenamiento?
4. ¿Puede la memoria de DRHEN aplicar reglas con verificación explícita para corregir los errores que ya contienen una regla correcta en el contexto?
5. ¿Hay un régimen de actividad real del agente en el que LIF diferido sea compatible con sus requisitos de homeostasis y plasticidad?
6. ¿Qué hardware y kernels harían competitiva la ruta SSD por bloques?

### Balance general

La investigación ha producido varias mejoras reales y también varias hipótesis que no sobrevivieron a pruebas más completas. La evidencia más sólida está en la asignación de crédito SNN, la memoria contrastiva con control de confianza, el efecto de apuntes externos en el Qwen real, el checkpointing SSM para memoria y el paralelismo por lote. La inicialización multiescala es el candidato experimental más reciente, pero aún necesita la prueba decisiva de aprendizaje sostenido y retención entre tareas heterogéneas.

---

## 10. Inventario de evidencia

Los registros originales relevantes se conservan en `lab_evidence/` dentro de este paquete:

- `ssm_v9_3/`: diseño, pruebas y métricas de checkpointing/SSD.
- `ssm_v9_4/`: informe, CSV de paralelismo y resumen de pruebas.
- `ssm_v9_5/`: ablación multiescala, retención, estrés de retardo, inferencia y pruebas.
- `variant_b_lazy_lif/`: informe, microbenchmark y perfil de recursos.
- `ctrnn_ann/`: CSV de resultados de las suites CTRNN/ANN v0.4 y v0.6.
- `current_smoke/`: salida del smoke test de la reconstrucción actual.
- `CURRENT_BUILD_VALIDATION_2026-12-01.txt`: validación repetida al crear este paquete.

El código histórico restante, las pruebas, los programas auxiliares y los informes previos se conservan en sus carpetas originales (`apps/`, `include/`, `tests/`, `docs/` y `reports/`).
