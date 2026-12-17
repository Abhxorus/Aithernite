# DRHEN Neural Architecture Lab — Fase 1

Laboratorio para enfrentar arquitecturas neuronales bajo exactamente las mismas condiciones.
Regla de la etapa: **ningún cerebro gana porque le dimos condiciones más favorables.**

## Estructura

| Archivo | Responsabilidad |
|---|---|
| `include/drhen/lab/coding.hpp` | Estímulos, codificadores (frecuencia, binario, latencia), decodificadores (conteo, primer disparo), ruido en pulsos |
| `include/drhen/lab/brain.hpp` | `IBrain`, `SpikingBrain` (cerebro del laboratorio), `LegacyAgentBrain` (Agent original) |
| `include/drhen/lab/architectures.hpp` | Fábrica: cada arquitectura es una combinación explícita de mecanismos |
| `include/drhen/lab/tasks.hpp` | Tareas comunes: SkillWorld, lógicas y temporales |
| `include/drhen/lab/experiment_manager.hpp` | Protocolo, semillas, evaluación congelada, informes |
| `apps/drhen_arch_lab.cpp` | Interfaz de línea de comandos |
| `include/drhen/lab/mlp_brain.hpp` | Control sin pulsos: FFN tipo LLM con actor-crítico y Adam |
| `tests/arch_lab_tests.cpp` | 20 pruebas, incluidas la equivalencia bit a bit con el Agent y el chequeo de gradiente |

El núcleo (`Network`, `Agent`, `SkillWorld`) no se modificó en esta fase.

## Tres ejes independientes

El plan original describía Binary Pulse, Rate Coded y Temporal Pulse como "neuronas". En el código
son combinaciones de tres mecanismos separados, y separarlos permite saber cuál produce cada efecto:

1. **Codificación de entrada**: cómo se convierte la observación en pulsos.
2. **Red**: neuronas LIF/ALIF, aprendizaje y, desde v7, retardos por sinapsis.
3. **Decodificación de salida**: cómo se convierten los pulsos de salida en una acción.

| Arquitectura | Entrada | Red | Salida |
|---|---|---|---|
| `baseline` | Frecuencia (Bernoulli, p = 0.25 × intensidad) | retardo 1 | conteo |
| `binary_pulse` | Tren regular, periodo 4, sin azar | retardo 1 | conteo |
| `temporal_pulse` | Latencia, periodo 4 | retardos 1–4 / 1–8 / 1–4 | primer disparo |
| `delays_only` (ablación) | Frecuencia | retardos de temporal_pulse | conteo |
| `first_spike_only` (ablación) | Frecuencia | retardo 1 | primer disparo |
| `legacy_agent` | `drhen::Agent` original | — | — |
| `ann_counts` (control) | Mismos pulsos que el Baseline, resumidos en conteos por canal | FFN tipo LLM sin pulsos | softmax |
| `ann_raster` (control) | Mismos pulsos, conteos + raster canal × tick | FFN tipo LLM sin pulsos | softmax |

Los tres codificadores entregan el mismo presupuesto de pulsos (~10 por canal activo en 40 ticks).

## Control sin pulsos (neuronas tipo LLM)

`MlpBrain` (`include/drhen/lab/mlp_brain.hpp`) usa el bloque feed-forward de un transformer:
`LayerNorm → Linear(d, 64) → GELU → Linear(64, acciones)` más una cabeza de valor. No incluye
atención: cada decisión es una sola ventana, no una secuencia de tokens.

Decisiones de diseño para que sea un control justo:

- **Misma señal de aprendizaje.** Solo recibe la recompensa. Se entrena con actor-crítico
  (retornos Monte Carlo con γ = 0.9, ventaja con el valor como constante, bonificación de entropía
  0.01, recorte de gradiente a norma 1) y Adam. Es la forma estándar de entrenar estas neuronas sin
  etiquetas; darle la respuesta correcta sería otra tarea.
- **Mismos pulsos.** Usa el mismo codificador de frecuencia que el Baseline y recibe el mismo ruido.
  `ann_counts` solo ve cuántos pulsos llegaron por canal, que es exactamente lo que transmite un
  código de frecuencia; `ann_raster` además ve en qué tick llegó cada pulso.
- **Exploración y evaluación.** Durante el entrenamiento muestrea acciones de su política; en la
  evaluación congelada elige la más probable.
- **Calibración separada.** La tasa de aprendizaje (0.001) se eligió con un barrido de 0.0003 a 0.01
  en las semillas 101–102, distintas de las de la comparación (1–5).
- **Coste.** Se informa en multiplicaciones-acumulación (MAC) por decisión; en los cerebros de
  pulsos, el coste es el número de eventos sinápticos (sumas). Una MAC cuesta varias veces más
  energía que una suma en hardware digital, así que los números no son directamente equivalentes.

Verificaciones: el gradiente analítico coincide con el numérico (diferencias finitas), aprende NOT
y XOR a ≥ 90 % solo con recompensa, el control por conteos recibe características idénticas para
las dos clases temporales (no puede ver el tiempo) y el de raster no.

## Garantías del protocolo

- **El Baseline es el cerebro actual.** `SpikingBrain` con frecuencia + conteo reproduce al Agent
  bit a bit: acciones, pulsos y pesos finales. Lo comprueban una prueba automática (con cerebro
  nuevo y con un cerebro v5 cargado) y `drhen_arch_lab --verify-baseline`. Por eso el laboratorio
  puede aplicar ruido a los pulsos del Baseline sin tocar `Agent`.
- **Mismo cableado.** La semilla del cerebro es la de la réplica: todas las arquitecturas tienen las
  mismas conexiones y pesos iniciales; los retardos usan un generador aparte.
- **Mismos episodios.** Las semillas de entorno salen de la réplica y del nombre de la tarea
  (no de su posición en el plan), y se comparten entre arquitecturas y condiciones de ruido.
- **Evaluación congelada** sobre una copia: no contamina el cerebro entrenado.
- **Determinismo.** `per_run.csv` y `learning_curve.csv` son idénticos entre ejecuciones y con
  cualquier número de hilos. El tiempo de reloj va aparte, en `timing.csv`.

## Tareas

| Familia | Tareas | Qué miden |
|---|---|---|
| skill | navigate, avoid, collect_return, moving_hazard | No regresión: la arquitectura sigue sabiendo actuar. Observaciones binarias: no tienen información temporal |
| logic | not, and, or, nand, xor, xor_and | Límites computacionales. Cada bit usa dos canales (valor 0 y valor 1), así la entrada (0,0) también produce pulsos |
| temporal | temporal_order, temporal_interval | Ambas clases tienen los mismos pulsos por canal; solo cambia el momento. Los pulsos llegan ya formados e iguales para todas las arquitecturas |

### Ventana de decisión

SkillWorld conserva la ventana histórica de 40 ticks. Las tareas de una sola decisión usan 120 ticks
(`--decision-window`). Motivo medido: con 40 ticks el Baseline decide con 1–3 pulsos de salida y el
~20 % de las decisiones no tiene ninguno (se toman al azar). En NOT pasaba de 78 % a 99 % al usar
120 ticks; en XOR de 54 % a 76 % (3 semillas, 2 000 episodios). A 40 ticks las pruebas lógicas
medían ruido de lectura, no capacidad de cómputo.

## Métricas

Por réplica (`per_run.csv`): éxito final de entrenamiento, episodios hasta 80 % (ventana móvil 50),
éxito en evaluación congelada por condición (limpia, `drop20` pérdida del 20 % de pulsos, `jitter2`
desfase ±2 ticks, `background2` pulsos espurios al 2 % por tick), pulsos de entrada y de red por
decisión, eventos sinápticos por decisión, latencia del primer pulso de salida, fracción de
decisiones sin salida, neuronas, sinapsis, parámetros entrenables, memoria y retardo máximo.

Agregados (`aggregates.csv`), diferencias pareadas por semilla frente a `baseline` con IC 95 %
(`paired_vs_baseline.csv`), curvas (`learning_curve.csv`), resumen (`summary.md`) y manifiesto
con la configuración completa.

## Uso

```powershell
# Comprobar la equivalencia del Baseline con el Agent original
.\build\Release\drhen_arch_lab.exe --verify-baseline

# Comparación completa de la Fase 1
.\build\Release\drhen_arch_lab.exe --out reports\arch_lab_phase1 `
  --archs baseline,binary_pulse,temporal_pulse,delays_only,first_spike_only --tasks all --seeds 5

# Lista de arquitecturas y tareas
.\build\Release\drhen_arch_lab.exe --list
```

## Pendiente

- Retención secuencial (entrenar una tarea tras otra y medir olvido) dentro del manager; hoy sigue
  disponible en `drhen_lab` con el Agent original.
- Interval Coded e Hybrid Temporal (Fase 4).
- Mostrar en el visualizador las arquitecturas del laboratorio.

## Primeros resultados (reports/arch_lab_phase1)

Configuración: 5 semillas, 12 tareas, 5 arquitecturas + política aleatoria; 300 episodios de
entrenamiento en SkillWorld y 1 500 en tareas de una decisión; evaluación congelada de 60 / 200
episodios por condición; curvas de 5 puntos × 20 episodios. Linux/g++, 2 hilos, 32 minutos.

Diferencias pareadas frente a `baseline` en evaluación limpia (IC 95 %, victorias/derrotas):

| Hallazgo | Evidencia |
|---|---|
| El decodificador de primer disparo es el que más perjudica | `first_spike_only` empeora con significancia en 8 de 12 tareas (p. ej. temporal_order −22.7 pp, 0/5); `temporal_pulse`, que lo incluye, empeora en las 12 |
| Los retardos aleatorios fijos no ayudan todavía | `delays_only` no mejora ninguna tarea con significancia; empeora XOR (−6.1 pp [−11.0, −1.2], 0/5); usa ~18 % menos pulsos en tareas lógicas |
| La entrada regular sin azar ayuda en lógica de varios bits | `binary_pulse`: XOR +8.0 pp [1.4, 14.6], xor_and +9.0 pp [2.7, 15.3], OR +7.6 pp [2.5, 12.7], todas 5/0; pero NOT −9.6 pp (0/5) y más sensible a la pérdida de pulsos |
| La red actual ya extrae orden temporal | `baseline` 81.9 % en temporal_order y 66.5 % en temporal_interval (azar 50 %) sin retardos |
| Control de cordura | En las tareas temporales `binary_pulse` y `baseline` dan resultados idénticos, como debe ser: el codificador no interviene |

Precauciones de lectura:

- La aparente robustez al ruido de `temporal_pulse` (−4.4 pp con pérdida de pulsos frente a −9.7 pp
  del Baseline) es un efecto suelo: ya está cerca del azar.
- Los parámetros comunes (5 Hz objetivo, tasa de aprendizaje, ventana) se calibraron históricamente
  para el Baseline. Las demás arquitecturas no se ajustaron por separado, así que la comparación
  todavía favorece al Baseline. Ajustar cada arquitectura con el mismo presupuesto de búsqueda es
  el siguiente paso para que la regla "mismas condiciones" sea completa.
- Los retardos son aleatorios y fijos. Que no ayuden no significa que los retardos no sirvan: la red
  todavía no puede elegir cuáles usar. Eso requiere plasticidad de retardos o e-prop.

## Resultados con el control sin pulsos (reports/arch_lab_phase1_control)

Misma configuración que `arch_lab_phase1` más `ann_counts` y `ann_raster` (480 ejecuciones,
30 minutos). Las 360 filas de los cerebros de pulsos son idénticas byte a byte a la corrida anterior.

| Familia | Baseline | Mejor SNN | ann_counts | ann_raster |
|---|---|---|---|---|
| SkillWorld (media 4 tareas) | 89.3 % | 89.3 % (baseline) | 95.3 % | 94.4 % |
| Lógicas (media 6 tareas) | 75.8 % | 79.1 % (binary_pulse) | 100.0 % | 99.7 % |
| Temporales (media 2 tareas) | 74.2 % | 74.2 % (baseline) | 50.9 % (no ve el tiempo) | 100.0 % |

Diferencias pareadas frente a `baseline` (IC 95 %, victorias/derrotas/empates): XOR +25.1 pp
[19.5, 30.7] 5/0/0 (`ann_counts`); xor_and +39.9 pp [33.2, 46.6] 5/0/0; temporal_order +18.1 pp
[14.4, 21.8] y temporal_interval +33.5 pp [28.5, 38.5] con `ann_raster`, ambas 5/0/0. En navigate
no hay diferencia (+0.3 pp, 4 empates); en collect_return la ventaja (+5 pp) no alcanza
significancia.

Ruido en tareas temporales (limpio / pérdida 20 % / desfase ±2 / espurios), temporal_order:
Baseline 81.9 / 53.2 / 53.0 / 52.0; `delays_only` 80.5 / 56.6 / 60.0 / 62.9; `ann_raster`
100 / 100 / 80.3 / 100.

Coste por decisión en tareas lógicas: Baseline ~5 400 eventos sinápticos (sumas) con ~4 100
sinapsis; `ann_counts` ~390 MAC con ~520 parámetros; `ann_raster` ~31 600 MAC con ~32 000
parámetros. Tiempo de reloj por decisión: ~2.6 ms el Baseline (simula 40–120 ticks) frente a
~3 µs y ~22 µs los controles.

### Cómo leer el contraste

- **La brecha mide sobre todo la regla de aprendizaje, no el tipo de neurona.** El control asigna
  crédito con el gradiente exacto (retropropagación); los cerebros de pulsos usan una regla local de
  tres factores con una sola señal de dopamina. Para separar neurona y aprendizaje hace falta el
  cruce que falta: una red de pulsos entrenada con gradientes sustitutos (o e-prop).
- **`ann_counts` es un control interno valioso.** Ve exactamente lo que transmite un código de
  frecuencia y queda al azar en las tareas temporales, como debe ser. Que el Baseline llegue a 82 %
  en temporal_order demuestra que la red de pulsos extrae información temporal que un lector de
  frecuencias no tiene.
- **Parte de la robustez del control viene de LayerNorm.** Perder el 20 % de los pulsos reduce los
  conteos de forma casi uniforme y la normalización lo cancela. La red de pulsos no tiene un
  mecanismo equivalente en la entrada.
- **`ann_raster` también sufre con el desfase** (−20 pp en temporal_order), porque sus pesos están
  atados a ticks concretos; aun así se mantiene muy por encima del Baseline.
- **Memoria.** La estimación de los cerebros de pulsos incluye tablas auxiliares y capacidad
  reservada de la simulación; no es solo el tamaño de los pesos.

## Paso 1 de mejora: lectura entrenada, entrenamiento con ruido y ajuste igualado

### Mecanismos nuevos

- **Capa de lectura entrenada** (`readout_plastic`, `readout_reservoir`). Una capa lineal lee los
  pulsos de todas las neuronas no-entrada durante la ventana (normalizados por los que emitiría
  una neurona a la tasa objetivo), aplica softmax y aprende con una regla local de tres factores
  con señal por acción: `dW[k][j] = readout_lr · RPE · (1[k = acción] − π_k) · x_j`. Es el
  gradiente de política del último nivel: cada salida recibe su propio error, en vez de una
  dopamina global. Entrena muestreando de π y se evalúa con la acción más probable.
  - `readout_plastic`: la red sigue aprendiendo con crédito enrutado hacia la acción leída.
  - `readout_reservoir`: la red queda congelada (sin plasticidad ni homeostasis); solo aprende la
    lectura. Separa "la red forma representaciones útiles" de "la red ya trae representaciones
    útiles al azar".
- **Entrenamiento con ruido** (`baseline_noisytrain`, `binary_pulse_noisytrain`): pierden el 20 %
  de los pulsos de entrada durante el entrenamiento. Heredan la configuración ajustada de su
  arquitectura base para que el ruido sea lo único que cambia.
- **Ajustes por arquitectura** (`--arch-override nombre:lr=…,hz=…,readout_lr=…`).

### Ajuste con el mismo presupuesto

`scripts/tune_architectures.py`: 6 configuraciones por arquitectura, semillas de calibración
101–102 (distintas de las de evaluación 1–5), 7 tareas (navigate, collect_return, and, xor,
xor_and, temporal_order, temporal_interval), criterio = éxito medio en evaluación limpia.
Resultados completos en `reports/arch_lab_step1_tuning/tuning_results.csv`.

| Arquitectura | Rejilla | Elegida | Puntaje de calibración |
|---|---|---|---|
| baseline | lr {0.004, 0.008, 0.016} × hz {5, 10} | lr 0.016, hz 10 | 81.6 % (por defecto 74.5 %) |
| binary_pulse | ídem | lr 0.008, hz 10 | 80.2 % |
| delays_only | ídem | lr 0.016, hz 10 | 79.5 % |
| first_spike_only | ídem | lr 0.008, hz 5 | 68.4 % |
| temporal_pulse | ídem | lr 0.016, hz 5 | 57.5 % |
| readout_plastic | readout_lr {0.003, 0.01, 0.03} × hz {5, 10} | readout_lr 0.003, hz 5 | 90.5 % |
| readout_reservoir | readout_lr {0.0003 … 0.1} | 0.0003 | 82.2 % |
| ann_counts | lr {0.0003, 0.001, 0.003} × ocultas {32, 64} | lr 0.001, 32 | 85.3 % |
| ann_raster | ídem | lr 0.001, 64 | 99.1 % |

Varias elecciones caen en el borde de la rejilla (baseline, delays_only, readout_plastic,
readout_reservoir): su óptimo real podría estar fuera de ella. Con `baseline` ajustado, el Baseline
ya no usa los parámetros históricos; la referencia sin ajustar está en `reports/arch_lab_phase1`.

### Resultados (reports/arch_lab_step1)

11 arquitecturas + política aleatoria, 12 tareas, 5 semillas (1–5), configuraciones ajustadas;
720 ejecuciones, 43 minutos. Éxito medio en evaluación limpia por familia:

| Familia | Baseline sin ajustar | Baseline ajustado | readout_reservoir | readout_plastic | binary_pulse_noisytrain | ann_counts | ann_raster |
|---|---|---|---|---|---|---|---|
| SkillWorld | 89.3 % | 90.7 % | 94.0 % | 93.3 % | 93.1 % | 93.2 % | 94.4 % |
| Lógicas | 75.8 % | 77.8 % | 96.2 % | **99.2 %** | 86.3 % | 100 % | 99.7 % |
| Temporales | 74.2 % | 73.5 % | 63.4 % | **79.7 %** | 62.0 % | 50.9 % | 100 % |

Diferencias pareadas frente al Baseline ajustado (IC 95 %, victorias/derrotas sobre tareas × semillas):

1. **La lectura era el cuello de botella principal en lógica.** `readout_plastic`: +21.3 pp
   [15.7, 27.0], 30/0. XOR 98.9 %, xor_and 96.4 % (Baseline 82.9 % y 62.2 %), al nivel del control
   sin pulsos. Aprende más rápido: XOR en 136 episodios (Baseline 452, `ann_counts` 297) y usa ~40 %
   menos pulsos por decisión (100 frente a 168) más 332 MAC de la lectura.
2. **Un reservorio aleatorio fijo ya contiene buena parte de esas representaciones.**
   `readout_reservoir` llega a 99.9 % en XOR sin aprender nada en la red. La plasticidad de la red
   aporta en lo más difícil: xor_and 96.4 % frente a 77.4 %, y tareas temporales 79.7 % frente a
   63.4 %.
3. **El ajuste de hiperparámetros apenas cambió las cosas.** Baseline ajustado frente al histórico:
   +1.3 pp en SkillWorld y +2.1 pp en lógica, ninguno significativo.
4. **Entrenar con ruido ayuda en lógica y SkillWorld, pero perjudica en tareas temporales.**
   `binary_pulse_noisytrain` frente a `binary_pulse`: +9.3 pp limpio en SkillWorld y +5.3 pp en
   lógica (significativos), y +9.4 pp con pérdida de pulsos en lógica. En tareas temporales baja
   16.4 pp en limpio: perder pulsos al entrenar destruye los patrones temporales que hay que aprender.
   Esto apoya la hipótesis de que el azar de la entrada hace de exploración.
5. **Con ajuste, los retardos sí ayudan en tareas temporales.** `delays_only` +5.5 pp [0.5, 10.6],
   8/1, y resiste mejor los pulsos espurios (69.8 % frente a 61.8 %).
6. **Lo que sigue sin resolverse:** las tareas temporales con ruido (todas las SNN caen a 52–70 %
   con desfase o pérdida de pulsos) y temporal_interval (`readout_plastic` 68.6 % frente a 100 % de
   `ann_raster`). La lectura actual suma pulsos de toda la ventana y pierde el orden interno.

## Paso 2 de mejora: lectura por tramos de la ventana

La capa de lectura del paso 1 suma los pulsos de cada neurona en toda la ventana. En el paso 2
(`readout_bins`) divide la ventana en B tramos consecutivos y cada neurona aporta B conteos, de modo
que la lectura distingue *cuándo* disparó cada neurona. Con B = 1 es exactamente la lectura del
paso 1 (verificado: mismos resultados byte a byte). La regla de aprendizaje no cambia.

- `readout_binned`: red que aprende + lectura por tramos.
- `readout_binned_delays`: lo mismo con los retardos de temporal_pulse.
- Ajustes nuevos: `bins=B` y `delays=0|1`.

Ajuste con presupuesto igual (6 configuraciones: tasa de lectura {0.003, 0.01} × tramos {4, 8, 16},
semillas 101–102; `reports/arch_lab_step2_tuning`): ambas eligen tasa 0.01 y 4 tramos (97.1 % y
96.1 % de calibración, frente a 90.5 % de `readout_plastic`). Control de confusión: con la misma
tasa 0.01, `readout_plastic` obtiene 51 % en temporal_interval y `readout_binned` 97 %; las 12
configuraciones por tramos superan el 87 % en esa tarea. La mejora viene de los tramos, no de la tasa.

### Resultados (reports/arch_lab_step2)

7 arquitecturas + política aleatoria, semillas 1–5, configuraciones ajustadas; 480 ejecuciones,
24 minutos. Las 360 filas compartidas con el paso 1 son idénticas byte a byte.

| Familia | Baseline | readout_plastic | readout_binned | readout_binned_delays | ann_raster |
|---|---|---|---|---|---|
| SkillWorld | 90.7 % | 93.3 % | 94.4 % | 93.0 % | 94.4 % |
| Lógicas | 77.8 % | 99.2 % | 99.4 % | 99.3 % | 99.7 % |
| temporal_order | 81.1 % | 90.9 % | 95.6 % | **97.9 %** | 100 % |
| temporal_interval | 65.8 % | 68.6 % | 66.8 % | 72.8 % | 100 % |

1. **temporal_order queda casi resuelto con tramos + retardos:** 97.9 %, las 5 semillas ≥ 91.5 %.
   Frente a la lectura sin tramos, la mejora (+4.7 pp con tramos solos) no alcanza significancia
   con 5 semillas.
2. **Los retardos aportan robustez temporal significativa** sobre la lectura por tramos: +7.9 pp
   [1.4, 14.4] con pérdida de pulsos, 7/1. En temporal_order con ruido: 86.4 / 80.6 / 80.1 %
   (pérdida / desfase / espurios), frente a 72.8 / 62.3 / 56.7 % sin retardos y 53 / 53 / 52 % del
   Baseline histórico.
3. **temporal_interval no mejoró, y la causa es inestabilidad, no capacidad.** Por semilla:
   `readout_binned` 73 / 53 / 74.5 / 49.5 / 84 %. Las curvas muestran que la red llega a 90–100 %
   y luego vuelve al azar (semilla 4: 100 % → 40 %), y que una semilla (2) queda en 50 % en todas
   las arquitecturas con lectura. Hipótesis por probar: la red sigue cambiando sus representaciones
   mientras la lectura intenta seguirlas, y la política de la lectura colapsa a una sola acción por
   falta de regularización de entropía (el control sin pulsos sí la tiene).
4. **Lección de método:** la calibración con 2 semillas dio 97 % en temporal_interval y no se
   confirmó con las semillas de evaluación. En tareas con mucha variación entre semillas hacen falta
   más semillas de calibración.
5. **Coste:** la lectura por tramos multiplica por 4 sus MAC (~1 300 por decisión en lógica) y la red
   gasta ~40 % menos pulsos que el Baseline; `ann_raster` usa ~31 600 MAC.

## Paso 3 de mejora: estabilización del aprendizaje

Motivo: en el paso 2, temporal_interval mostraba que la red llegaba a resolver la tarea y luego la
perdía, o se quedaba en el azar con algunas semillas. Tres mecanismos sobre `readout_binned_delays`
(todos en 0 reproducen el paso 2 bit a bit):

- **Entropía en la lectura** (`entropy=β`): `dz_k += −β · π_k (log π_k + H)`; evita que la política
  colapse a una sola acción.
- **Tasa de lectura decreciente** (`decay=τ`): `lr / (1 + t/τ)`, con t = decisiones aprendidas.
- **Plasticidad de la red decreciente** (`anneal=τ`): la dopamina que recibe la red se escala por
  `1 / (1 + t/τ)`; la red deja de mover sus representaciones mientras la lectura las aprende.

Arquitecturas: `stab_entropy`, `stab_lrdecay`, `stab_netanneal`, `stab_all`. Calibración con
4 semillas (101–104; lección del paso 2) en 5 tareas: todas las configuraciones quedaron entre
93 % y 94.6 %, sin diferencias claras (`reports/arch_lab_step3_tuning`). Métricas de estabilidad:
`scripts/stability_report.py` (pico, final, caída desde el pico, semillas que olvidan, peor semilla).

### Resultados (reports/arch_lab_step3, semillas 1–5)

| | Base (paso 2) | stab_entropy | stab_lrdecay | stab_netanneal | stab_all | ann_raster |
|---|---|---|---|---|---|---|
| SkillWorld | 93.0 % | 92.8 % | 93.7 % | 93.2 % | 89.4 % | 94.4 % |
| Lógicas | 99.3 % | 99.2 % | 99.4 % | 99.4 % | 99.2 % | 99.7 % |
| temporal_order | 97.9 % | 98.2 % | 98.8 % | 99.0 % | 97.5 % | 100 % |
| temporal_interval | 72.8 % | 67.1 % | 76.1 % | 74.2 % | **85.9 %** | 100 % |

En temporal_interval, las semillas 2 y 4 se quedaban en el azar (53 % y 49.5 %) con la base y con
cada mecanismo por separado; `stab_all` las lleva a 77.5 % y 89 %, sin semillas que olviden más de
20 pp (peor semilla 77.5 %, frente a 49.5 %). Con 5 semillas la diferencia no era significativa,
así que se confirmó con 20 semillas (`reports/arch_lab_step3_confirm`):

- `stab_all` frente a la base en temporal_interval: **+14.8 pp [5.5, 24.2], Wilcoxon p = 0.004**;
  semillas por debajo de 60 %: de 8/20 a 1/20. Sin coste en temporal_order ni xor_and.
- Componentes: quitar el recocido de la red es lo que más resta (−6.1 pp, p = 0.053); la entropía
  sola no basta (+7.2 pp, no significativo); el decaimiento de la tasa de lectura casi no aporta
  (−1.6 pp al quitarlo). Lo que estabiliza es que la red deje de moverse (recocido) mientras la
  lectura sigue explorando (entropía).
- Precaución: en las 5 semillas de la comparación completa, `stab_all` bajó 3.6 pp en SkillWorld
  (no significativo; una semilla de avoid colapsó). Falta confirmar con más semillas si la
  estabilización perjudica las tareas de varios pasos, y probar la variante sin decaimiento.

## Paso 4: e-prop (señal de aprendizaje por neurona)

Hasta el paso 3, la red aprende con STDP + dopamina y crédito enrutado por acción: una aproximación
de un salto que solo mira las conexiones directas de cada neurona oculta a la salida. e-prop
(Bellec et al., 2020) da a cada neurona su propia señal de aprendizaje.

Implementación (`NetworkRule::Eprop` en `SpikingBrain`; requiere la capa de lectura):

- **Elegibilidad por sinapsis** acumulada en la ventana: `E_ji = Σ_t ψ_j(t) · x̄_i(t − d_ji)`.
  `ψ_j` es la derivada sustituta de la neurona postsináptica, `γ · max(0, 1 − |v − umbral| / umbral)`
  (γ si disparó), y `x̄_i` la traza presináptica filtrada con τ_m, tomada en el tick que corresponde
  al retardo de la sinapsis.
- **Señal de aprendizaje**: `L_j = Σ_k B_jk (1[k = a] − π_k)`, el error de la lectura proyectado a
  la neurona j. Dos variantes: `eprop_symmetric` (B = pesos de la lectura sumados sobre los tramos
  de j) y `eprop_random` (B aleatoria fija: feedback alignment).
- **Actualización**: `Δw_ji = η · RPE · L_j · E_ji`, opcionalmente con Adam por sinapsis
  (`eprop_adam=1`), como en la formulación original. Sustituye al STDP con dopamina; la homeostasis
  y la estabilización del paso 3 (entropía, decaimientos, recocido que también escala η) se mantienen.
- Núcleo: dos funciones nuevas en `Network` que no cambian ningún comportamiento existente
  (`adjust_weight`, `normalize_plastic_inputs`) y un accesor (`effective_threshold`). Huella de
  regresión idéntica.

Corrección durante el paso: la primera versión sumaba los pesos de la lectura de los 4 tramos y
los aplicaba a la elegibilidad de toda la ventana, lo que mezcla el crédito entre tramos. La versión
actual acumula elegibilidad y señal de aprendizaje por tramo (`Σ_b L_j[b] · E_ji[b]`). Todos los
resultados de abajo son de la versión corregida; los de la defectuosa se descartaron (la conclusión
era la misma).

### Resultados

Calibración (6 tasas con Adam, semillas 101–104, mismas 5 tareas del paso 3): simétrico 87–90 %,
aleatorio 87–93 %, sin tendencia clara con la tasa; `stab_all` obtuvo 94.1 % en la misma calibración.

Confirmación con 20 semillas (`reports/arch_lab_step4_confirm`), emparejada con
`reports/arch_lab_step3_confirm`. "Piso" = la misma arquitectura con tasa de e-prop 0: la red no
cambia sus pesos (solo homeostasis), con lectura por tramos, retardos y estabilización.

| Tarea | Piso (red sin aprender) | Base paso 2 (STDP, sin estabilizar) | stab_all (STDP enrutado) | e-prop simétrico | e-prop aleatorio |
|---|---|---|---|---|---|
| temporal_interval | 84.2 % | 72.5 % | 87.4 % | 79.1 % | 81.4 % |
| temporal_order | 95.8 % | 98.7 % | 98.6 % | 96.2 % | 95.0 % |
| xor_and | 89.8 % | 96.3 % | 96.0 % | 91.5 % | 86.8 % |

1. **e-prop no mejora sobre la red que no aprende.** Simétrico frente al piso: −5.1 / +0.5 / +1.7 pp
   (solo el último apenas significativo, p = 0.049); aleatorio: −2.8 / −0.7 / −3.0 pp.
2. **e-prop queda por debajo del STDP enrutado** en temporal_order (−2.4 pp, p = 0.025) y xor_and
   (−4.5 pp, p = 0.001; aleatorio −9.2 pp, 0/19).
3. **El STDP enrutado aporta, pero poco** frente al piso: +2.8 pp en temporal_order (p = 0.006),
   +6.2 pp en xor_and (p < 0.001), +3.2 pp en temporal_interval (no significativo).
4. **La plasticidad sin estabilizar perjudicaba:** la base del paso 2 (72.5 %) queda por debajo del
   piso (84.2 %) en temporal_interval. Buena parte de lo que logró el paso 3 fue deshacer ese daño.
5. **No es que e-prop no mueva los pesos:** con la tasa elegida cambia 19–32 % de la magnitud de
   los pesos plásticos en 1 500 episodios, frente a ~36 % del STDP enrutado. La dirección que propone
   no resulta útil en este escenario.

Lectura: en estas tareas, la mayor parte del rendimiento viene de una red aleatoria con homeostasis
y retardos más una lectura entrenada (computación de reservorio), y ninguna de las dos reglas de
aprendizaje de la red forma todavía representaciones claramente mejores. Hipótesis principal sobre
e-prop: con recompensa escalar, una sola muestra por decisión y miles de sinapsis, la estimación del
gradiente es demasiado ruidosa (el control sin pulsos usa el mismo tipo de señal, pero con gradientes
exactos sobre características deterministas). Prueba directa pendiente: e-prop supervisado, con el
error exacto de cada salida en lugar de la recompensa; es además el modo de entrenamiento de un
modelo de lenguaje.

Comparación completa (`reports/arch_lab_step4`, 12 tareas × 5 semillas; las 180 filas compartidas
con el paso 3 son idénticas): frente a `stab_all`, e-prop simétrico +2.7 pp en SkillWorld (no
significativo), −2.3 pp en lógica [−3.6, −0.9] (1/17) y −10.8 pp en temporales (no significativo);
aleatorio −0.6 / −1.9 [−3.1, −0.6] / −5.0 pp. e-prop también resiste peor la pérdida de pulsos en
lógica (91–92 % frente a 97 %).

## Paso 5: e-prop supervisado

**Qué cambia.** Solo la señal que recibe la red. Con `eprop_supervised`, `eprop_learn` usa el error
exacto contra la acción correcta, `1[k = objetivo] − π_k`, sin multiplicar por la RPE. La lectura
sigue aprendiendo igual, así el piso (`eprop_lr = 0`) del paso 4 sigue siendo comparable. El objetivo
se deduce de la recompensa solo en tareas de 2 acciones (r > 0: acertó; si no, la otra acción);
en SkillWorld no se puede deducir y se mantiene la señal de recompensa. Arquitecturas:
`eprop_sup_symmetric` y `eprop_sup_random`; ajuste `eprop_sup=1`.

**Limitación del experimento.** Con 2 acciones, la recompensa ±1 ya contiene la etiqueta, de modo que
la señal supervisada no trae más información: cambia la ponderación del error (π de la acción
equivocada frente a π de la correcta) y desaparece la línea base de la recompensa. La prueba de
fondo de "la señal es demasiado ruidosa" necesitaría tareas con más acciones.

**Resultados** (20 semillas, `reports/arch_lab_step5_confirm`; calibración con 4 semillas en
`reports/arch_lab_step5_tuning`, sin tendencia clara con la tasa):

| Tarea | Piso | stab_all | e-prop recompensa (sim.) | supervisado (sim.) | supervisado (aleat.) |
|---|---|---|---|---|---|
| temporal_interval | 84.2 % | 87.4 % | 79.1 % | 76.0 % | 80.9 % |
| temporal_order | 95.8 % | 98.6 % | 96.2 % | 95.7 % | 96.6 % |
| xor_and | 89.8 % | 96.0 % | 91.5 % | 94.9 % | 88.5 % |

1. **En xor_and, el supervisado simétrico sí aprende:** +5.2 pp sobre el piso [+3.2, +7.1] (17/3) y
   +3.5 pp sobre e-prop con recompensa. Queda a −1.1 pp de `stab_all` (no significativo). Es la
   primera vez que e-prop supera claramente al piso.
2. **En las tareas temporales no ayuda:** temporal_order igual al piso; temporal_interval peor
   (−8.2 pp, [−15.4, −0.9]), con mucha variación entre semillas.
3. **La retroalimentación aleatoria no se beneficia** de la señal supervisada.
4. `stab_all` sigue siendo la mejor regla de la red en las tres tareas (el supervisado queda por
   debajo en temporal_order, −2.9 pp, y temporal_interval, −11.3 pp).

Lectura: la forma de la señal importa en la tarea de lógica, donde hace falta que la capa oculta forme
una combinación no lineal. En las temporales, la elegibilidad usa una traza con constante de tiempo
τ_m (20 ticks), y el intervalo largo/corto puede no caber ahí (hipótesis, sin probar). No se comparó
en la matriz completa de 12 tareas (solo en estas tres, con evaluación limpia, para ahorrar tiempo).

## Paso 6: predicción del siguiente carácter (`nextchar`, `nextchar3`)

**La tarea.** Corpus sintético de 40 000 símbolos generado de forma determinista con una gramática
propia (sujeto + verbo + complemento + circunstancia; 44 fragmentos de frase; no es texto natural).
Alfabeto de 27 símbolos (a–z y espacio). La entrada son los k caracteres anteriores en one-hot
(`nextchar` k = 2: 54 canales; `nextchar3` k = 3: 81 canales) y las 27 acciones son los posibles
siguientes caracteres. Recompensa ±1 como en las demás tareas, así el control ANN y las SNN reciben
exactamente la misma información. `drhen_arch_lab --language-reference` imprime los techos del corpus
(en muestra, sin suavizado, para un cerebro que solo ve k caracteres):

| Contexto | Mejor constante | Consulta por contexto (acierto) | Consulta por contexto (bits) | Contextos |
|---|---|---|---|---|
| 1 | 21.2 % | 39.1 % | 2.50 | 22 |
| 2 | 21.2 % | 60.1 % | 1.38 | 128 |
| 3 | 21.2 % | 77.2 % | 0.79 | 289 |

La entropía de los símbolos sin contexto es 3.80 bits. Las tareas de lenguaje no entran en `--tasks all`.
Para medir bits por carácter los cerebros exponen `policy()` (solo los que tienen una distribución
sobre acciones: lectura entrenada y controles ANN); `per_run.csv` añade la columna `eval_clean_bits`
solo cuando hay tareas de lenguaje (probabilidad mínima 1e-6 para acotar el máximo a ~20 bits).

**Resultados** (`reports/arch_lab_step6`; calibración con 3 semillas en `reports/arch_lab_step6_tuning`;
`nextchar` k = 2, 5 semillas, 6 000 episodios de entrenamiento, 1 000 de evaluación; no se corrió
`nextchar3`):

| Arquitectura | Acierto | Bits por carácter | Entrenamiento | Evaluación por decisión |
|---|---|---|---|---|
| ann_counts (control) | 37.6 ± 3.3 % | 5.69 | 0.2 s | 9 µs |
| ann_raster (control) | 34.3 ± 3.7 % | 5.87 | 9 s | 148 µs |
| piso (red sin aprender + lectura) | 33.6 ± 4.3 % | 7.01 | 55 s | 3.95 ms |
| stab_all (STDP enrutado) | 27.4 ± 10.6 % | 10.75 | 43 s | 5.73 ms |

Referencias: constante 21.2 %; techo de consulta con 2 caracteres 60.1 % y 1.38 bits.

1. **Ninguna arquitectura se acerca al techo.** El mejor control llega a 37.6 % frente a un techo del
   60 %. Las curvas siguen subiendo a los 6 000 episodios, así que están sin converger: con solo
   recompensa ±1 y 27 acciones, aprender es lento incluso para el control.
2. **Entre arquitecturas no hay diferencias significativas** con 5 semillas (control − piso: +3.9 pp
   [−1.9, +9.8]; stab_all − piso: −6.2 pp [−22.1, +9.7]). stab_all tiene una variación entre semillas
   muy grande (±10.6 pp).
3. **Los bits por carácter son peores que no usar contexto** (3.80 bits) en todas las arquitecturas:
   una política entrenada por gradiente de política con recompensa ±1 queda sobreconfiada y no está
   calibrada como distribución. Esta métrica no sirve para comparar hasta entrenar con entropía
   cruzada (señal supervisada).
4. **Costo:** la SNN simulada en CPU tarda 4–6 ms por decisión frente a 9 µs del control con conteos
   (unas 400–600 veces más).
5. **El piso rinde igual o mejor que stab_all** aquí: la plasticidad de la red no aporta, y con 27
   acciones el STDP enrutado (crédito por grupo de salida) ni siquiera es la regla adecuada.

Lectura: este experimento no responde todavía a la pregunta del límite del reservorio, porque el
cuello de botella es la señal de aprendizaje (reforzamiento con 27 acciones), no la red. El paso
natural es entrenar la lectura (y el control) con la etiqueta correcta, es decir, entropía cruzada
supervisada, que es como se entrena un modelo de lenguaje.

## Paso 7: costo real a igual precisión (`drhen_cost_bench`)

Pregunta: ¿saltarse multiplicaciones hace más barata a la SNN? Se añadió `FrozenEventNet`
(`include/drhen/lab/event_engine.hpp`): simulación por eventos de una red congelada que solo integra las
neuronas con corriente (decaimiento exacto de las demás por tabla de potencias), mantiene el orden de
integración, propagación y entrega retardada de `Network::tick`, y evalúa las neuronas ruidosas de salida
en cada tick (consumen la misma secuencia aleatoria). `SpikingBrain` lo usa con `event_driven` (ajuste
`events=1`) cuando está congelado y con lectura entrenada, y calcula la lectura de forma dispersa (suma por
pulso). Solo admite neuronas LIF sin adaptación. Verificación: ≥ 99 % de coincidencia en acciones y en
número de pulsos con la simulación densa (en las medidas del reporte, el acierto fue idéntico salvo una
corrida de temporal_order con 0.8 pp de diferencia por redondeo de punto flotante).

Resultados, tabla y límites: `reports/arch_lab_step7_cost/README.md`. Resumen: el motor por eventos es
4.4–7.3 veces más rápido que la simulación densa, pero en xor_and el control más pequeño necesita 35–85
veces menos operaciones y su tiempo es 25–45 veces menor (1 000 veces menor con producto matriz-vector
ajustado). Solo en las tareas temporales (control raster, que expande el tiempo en cientos de entradas) las
operaciones son del mismo orden (5 342 eventos frente a 4 848–8 728 multiplicaciones-acumulación); en
CPU, la SNN sigue siendo 20–40 veces más lenta. La ventaja potencial (una suma por evento frente a una
multiplicación-acumulación) solo sería útil en hardware que la aproveche, y no se midió aquí.

## Siguientes experimentos (diseño)

Tras el paso 7 se diseñaron dos experimentos nuevos, todavía sin implementar: retención al aprender A y luego
B (incluye crecimiento de estructura protegida frente a congelar la red y reentrenar solo la lectura) y
capacidad y olvido al almacenar hechos. Detalle, criterios de decisión y fases del plan del agente:
`docs/plan_agente_expertos.md`.
