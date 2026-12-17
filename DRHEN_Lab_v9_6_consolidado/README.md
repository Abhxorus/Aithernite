# D.R.H.E.N. — Dynamic Research Heuristic Evolution Network

## Línea activa (v8.0): laboratorio de agente con memoria — `agent_lab/`

Una caja agéntica local que aloja un modelo abierto y mide si una memoria externa (apuntes + expertos pequeños en CPU,
consolidados en un «sueño» cuando el agente está ocioso) mejora su trabajo sin entrenar el modelo grande.
Empieza por `agent_lab/INSTRUCCIONES_WINDOWS.md`; el resumen técnico está en `agent_lab/README_ES.md` y las decisiones
en `docs/agent_lab.md`.

```bash
cd agent_lab
python -m drhen_agent selftest      # sin modelo ni GPU
python -m drhen_agent doctor        # comprueba GPU, Docker y modelo
python -m drhen_agent run --preset humo
```

## Agent Lab con modelo real (v8.8) — `docs/agent_lab_real.md`

Primeras pruebas en la portátil (RTX 4060, `qwen2.5:7b`, 46 tok/s). Se corrigieron 8 fallos del laboratorio que solo
aparecían con un modelo real. Resultado (3 semillas): con apuntes el modelo resuelve el 67 % de las tareas mientras
aprende, frente al 40 % sin memoria (+27 puntos, IC 95 % [+7, +47]). Los expertos actuales no aportan: tienen un fallo
de diseño identificado. v8.9: expertos por regla rediseñados (98 % de cobertura); el cuello de botella pasa a ser
que el modelo aplique las reglas que se le entregan (56 % de los fallos finales tenían la regla en la memoria).

## Control transformer (v8.1): TinyGPT en C++20 — `include/drhen/tf/`

Transformer pequeño propio (CPU, sin dependencias, gradiente verificado en doble precisión, caché KV) y su
experimento sobre la tarea `nextchar` de las SNN. Detalle y resultados: `docs/transformer_lab.md`.

```bash
cmake --build build --target drhen_tf_nextchar tf_tests
./build/tf_tests
./build/drhen_tf_nextchar --seeds 5 --out reports/tf_nextchar   # ≈ 5 min en un hilo
```

## Batería secuencial (v8.2): MLP, GRU y TinyGPT — `apps/drhen_seq_bench.cpp`

Misma supervisión, mismos parámetros (≈ 27 k), 10 semillas con corpus propios, evaluación en tres tipos de
corpus y entrenamiento con entropía cruzada o solo ±1. Conclusión principal: la diferencia con las SNN venía
sobre todo de la señal de aprendizaje. Detalle: `docs/seq_bench.md`; resultados en `reports/seq_bench/`.

```bash
./build/drhen_seq_bench --seeds 10 --out reports/seq_bench   # ≈ 30 min en 2 hilos; --rapido para probar
```

## Aprendizaje continuo (v8.3) — `apps/drhen_cl_bench.cpp`

Aprender, retener, adaptarse a un cambio de reglas y transferir a situaciones nunca vistas. Compara entrenamiento
secuencial, repetición, repetición con contraste y tabla externa, con MLP, GRU y TinyGPT. Conclusión principal: el
método de memoria decide la retención y la adaptación, no la arquitectura. Detalle: `docs/cl_bench.md`.

```bash
./build/drhen_cl_bench --seeds 10 --out reports/cl_bench   # ≈ 6 min en 2 hilos; --rapido para probar
```

## Estrés de la memoria (v8.4) — `apps/drhen_cl_stress.cpp`

Cambios repetidos con reversión, 10 % de etiquetas falsas y cambios en un solo contexto, con cinco políticas de
memoria. Resultado principal: el contraste ingenuo se corrompe con ruido; exigir confirmación (3 observaciones) lo
resuelve. Detalle: `docs/cl_stress.md`.

```bash
./build/drhen_cl_stress --seeds 10 --out reports/cl_stress   # ≈ 16 min en 2 hilos
```

## Identidad de situaciones (v8.5) — `apps/drhen_identity_bench.cpp`

La memoria ya no recibe la identidad de cada situación: tiene que reconocerla con atributos irrelevantes que
cambian. La representación aprendida por una red pequeña llega al 99 % (100 % con la identidad dada); la similitud
cruda falla. Debilidad encontrada: confunde situaciones que antes se comportaban igual. v8.6: ponderar los atributos por
la relevancia que la red les asigna lo resuelve (100 %, igual que con la identidad dada). Detalle:
`docs/identity_bench.md`.

```bash
./build/drhen_identity_bench --out reports/identity_bench   # ≈ 7 s
```

## Regulador contextual (v8.7) — `apps/drhen_regulator_bench.cpp`

La iluminación, antes irrelevante, empieza a importar (en todas partes, en un lugar o en un color). Dividir solo las
situaciones cuyos recuerdos se contradicen descubre dónde importa (89–94 % frente a 50 % con la relevancia fija). Falla
ante un sensor que miente siempre igual: sin comprobar contra el mundo, no se distingue de un cambio real. Detalle:
`docs/regulator_bench.md`.

```bash
./build/drhen_regulator_bench --out reports/regulator_bench   # ≈ 90 s en 2 hilos
```

## Archivo: laboratorio de redes de pulsos (SNN)

**Pausado, no descartado** (congelado en su última versión estable), con las notas obtenidas en `docs/snn_lab_archivo.md`
(huella de verificación en `tools/snn_huella/`). Lo que sigue es la documentación original de esa línea.

---

Laboratorio de redes neuronales de pulsos (SNN) en C++20. Este repositorio conserva el núcleo
histórico de Skill Lab y añade entrenamiento paralelo A/B, el formato cerebral DRHN v6 y una
arquitectura evolutiva con LIF/ALIF, sinaptogénesis, neurogénesis excitatoria, poda y experimentos
comparativos reproducibles.

## Compilar y ejecutar

```bash
cmake -S . -B build                 # Release por defecto (en Visual Studio: abrir la carpeta)
cmake --build build -j
ctest --test-dir build              # 7 suites + 4 pruebas de humo del perfilador (incluye pruebas estadísticas lentas)

# Entrenamiento continuo con cambios de reglas
./build/drhen_train --schedule normal:1000,mirrored:1500,swapped:1500,normal:1500 \
                    --report 250 --csv curva.csv --save cerebro.bin --probe 300

# Comparar con el algoritmo anterior o aislar el efecto de consumir trazas
./build/drhen_bench --seeds 20 --credit global
./build/drhen_bench --seeds 20 --credit global --clear-eligibility
./build/drhen_bench --seeds 20 --credit routed

# Banco de pruebas de habilidades: entrena tareas secuenciales y mide retención/transferencia
./build/drhen_lab --seeds 10 --train-episodes 500 --eval-episodes 150 \
                  --csv reports/phase2_0_skill_matrix.csv

# Comparación controlada de tamaño: 200 episodios de navegación por cerebro
./build/drhen_lab --size-compare reports/size_compare_navigation \
                  --size-episodes 200 --small-hidden 40 --small-hidden-i 10 \
                  --large-hidden 240 --large-hidden-i 60 --seed-start 1

# Comparación evolutiva de tamaño: 3 poblaciones x 5 semillas x 200 episodios
./build/drhen_lab --size-evolution reports/size_evolution_navigation \
                  --size-episodes 200 --size-seeds 5 --seed-start 1

# Control diagnóstico: permite intentar crecimiento sin esperar autorización G
./build/drhen_lab --size-evolution reports/size_evolution_exploratory \
                  --size-episodes 200 --size-seeds 5 --seed-start 1 --growth-exploratory

# Línea base aleatoria y reanudar un cerebro guardado
./build/drhen_train --random --schedule normal:1000
./build/drhen_train --load cerebro.bin --schedule normal:500
```

## Estructura

| Carpeta / módulo | Qué contiene |
|---|---|
| `drhen_core` (`network`, `topology`, `neuron_types`) | Registro LIF/ALIF extensible, sinapsis E/I, STDP + dopamina, homeostasis, topología evolutiva, DRHN v5/v6 |
| `drhen_sim` (`gridworld`, `skill_world`, `agent`) | Mundos de reglas y tareas de habilidades; agente que conecta sensores, cerebro y recompensas |
| `apps/drhen_train` | Entrenamiento continuo del entorno original y métricas por episodio |
| `apps/drhen_lab` | Secuencias de tareas, evaluación congelada, métricas neuronales y CSV de retención/transferencia |
| `tests/` | Núcleo, entorno original, aprendizaje estadístico, SkillWorld y congelación de evaluación |

## Cómo aprende

1. **Dinámica LIF correcta**: sin entrada no hay actividad espontánea; los spikes viajan entre
   neuronas con 1 tick de retardo; las inhibitorias restan (ley de Dale).
2. **Tres factores**: el STDP por pares no cambia el peso directamente; deja una *traza de
   elegibilidad* por sinapsis. Cuando llega **dopamina** (recompensa − recompensa esperada) las
   trazas se convierten en cambios de peso. En el modo predeterminado, el crédito se enruta según
   la acción elegida: las salidas ganadoras reciben factor 1, las demás 0, y las conexiones que
   terminan en neuronas ocultas reciben una fracción basada en cuánto proyectan al grupo ganador.
   Las trazas de elegibilidad se consumen después de cada recompensa; las trazas STDP pre/post
   siguen vivas. `--credit global` recupera el modulador global anterior.
3. **Estabilidad**: umbral adaptativo (homeostasis), normalización de la suma de pesos entrantes
   (competencia sináptica) e inhibición lateral entre acciones (winner-take-all).
4. **Aprendizaje continuo**: el aprendizaje nunca se apaga (solo se congela a propósito para
   medir). El mundo cambia de reglas y el agente se readapta.

Unidades: 1 tick = 1 ms simulado; potencial adimensional (reposo 0, umbral 1).

## Resultados medidos de la línea base histórica (crédito global; Linux, g++, un hilo)

- Azar: ~18 % de episodios alcanzan el objetivo.
- Cerebro de 182 neuronas / ~4 700 sinapsis, 1 500 episodios: **48 %–92 % según la semilla**
  (10 semillas, media ~73 %). Archivo de cerebro: ~125 KB. Velocidad: ~200 000 ticks/s en un
  hilo (≈ 1 000 episodios en 2-6 s según lo largos que sean).
- Con cambios de reglas (acciones invertidas, valencia invertida) el rendimiento se desploma y
  se **recupera sin intervención**; en 2 semillas probadas llega a 40–83 % bajo la regla nueva y
  vuelve a ~90 % al regresar a la regla original (ver `curva.csv`).

## Autocalibración de la actividad (Fase 2)

La varianza entre semillas se redujo calibrando **la tasa de disparo objetivo** (homeostasis
de umbral). Medido con `drhen_bench` (1 500 episodios, últimos 300, 20 semillas salvo indicación):

| Configuración | Media | Peor semilla |
|---|---|---|
| Fase 1 original (umbral clásico) | 46 % | 30 % |
| Controlador de tasa, objetivo 2/3 Hz (anterior por defecto) | 79 % | 58 % |
| Controlador de tasa, objetivo **5 Hz** (nuevo por defecto) | **83 %** | **77 %** |
| Igual, 40 semillas (21-40 no usadas para afinar) | 83 % | 77 % |
| Regla proporcional de Gemini (`--homeo-mode 2`), objetivo 4 / 5 / 7 / 10 Hz | 84 / 84 / 85 / 83 % | 79 / 77 / 76 / 68 % |
| Regla de Gemini con su valor literal (50 Hz) | 58 % | 40 % |

- Con cambios de reglas (normal → invertidas → valencia → normal) el nuevo valor mejora todas
  las fases: 80 / 83 / 84 / 80 % frente a 71 / 75 / 78 / 73 %.
- Lo que importa es la tasa objetivo, no la forma del controlador (los modos 1 y 2 rinden igual).
  Con 2-3 Hz la decisión se toma con ~1 spike por ventana y el aprendizaje es ruidoso.
- `theta_max = 6` empeora el aprendizaje (77 %); la ventana de 40 ticks es el mejor punto
  probado (20 → 77 %, 80 → 76 %).

## Asignación de crédito por acción (Fase 2.1)

El modo predeterminado ahora es `--credit routed`. Para cada recompensa, el agente calcula un
factor de crédito por neurona postsináptica. Las neuronas de la acción seleccionada reciben 1;
las de otras acciones reciben 0. En neuronas ocultas, el factor es la proporción del peso
excitatorio de salida que conecta con el grupo elegido. Las sinapsis plásticas se actualizan
por `dopamina × elegibilidad × crédito`; después se consume la elegibilidad para evitar que una
acción posterior vuelva a reutilizar la misma traza. Los potenciales y las trazas STDP pre/post
no se reinician.

Medición de referencia en Linux/g++, 20 semillas emparejadas (1-20), 1 500 episodios por
semilla y éxito calculado en los últimos 300 episodios:

| Variante | Media | Mín. | Máx. |
|---|---:|---:|---:|
| Global histórico | 83.30 % | 77.00 % | 87.00 % |
| Global + consumir elegibilidad | 84.65 % | 78.67 % | 90.67 % |
| **Crédito enrutado (predeterminado)** | **89.42 %** | **85.67 %** | **93.00 %** |

En una comparación pareada por semilla, el crédito enrutado ganó en las 20 semillas frente al
global histórico: mejora media +6.12 puntos porcentuales (IC 95 %: +5.06 a +7.18). Frente a
limpiar elegibilidad manteniendo el crédito global, ganó también en las 20 semillas: +4.77 puntos
(IC 95 %: +3.16 a +6.37). Limpiar las trazas con crédito global mejoró +1.35 puntos (IC 95 %:
−0.47 a +3.17), por lo que esa diferencia no quedó demostrada con esta muestra. Esto apoya que
el problema principal era la atribución de crédito, no solo la persistencia de elegibilidad.

Prueba de adaptación de menor tamaño (5 semillas, 1 200 episodios por estación, últimos 200
medidos), con la secuencia normal → acciones invertidas → valencia invertida → normal:

| Variante | Normal | Invertida | Valencia | Regreso a normal |
|---|---:|---:|---:|---:|
| Global histórico | 80.0 % | 82.0 % | 81.6 % | 77.0 % |
| **Crédito enrutado** | **87.8 %** | 83.0 % | **86.4 %** | **85.8 %** |

La muestra de adaptación es pequeña y no demuestra superioridad en todas las semillas o entornos.
El algoritmo tampoco es una demostración de causalidad neuronal completa: la relevancia oculta
es una aproximación basada en las proyecciones excitatorias directas a grupos de salida.
El detalle por semilla y los comandos están en `reports/phase2_1_credit_assignment.md`.

Para reproducir exactamente la línea base: `--credit global`. Para aislar el efecto de limpiar
elegibilidad sin cambiar el crédito: `--credit global --clear-eligibility`.

## Límites conocidos (trabajo de las siguientes fases)

- **La varianza entre semillas se redujo con crédito enrutado**, pero el cableado inicial todavía
  influye. Falta calibración automática de la ganancia de la red.
- **Sensible al tamaño**: con 300 neuronas ocultas algunas semillas no aprenden (se reescalan
  los pesos por fan-in, pero no basta).
- La readaptación sigue siendo más difícil que el aprendizaje inicial. La prueba pequeña de Fase
  2.1 no sustituye una validación amplia de cambios de reglas.
- El moldeado de recompensa (potencial) está activado por defecto; sin él mejora, pero menos
  (`--no-shaping`).
- **Todavía no hay estructuras de especialización**: la plasticidad estructural (crecer/podar,
  neurogénesis, energía, estrés) del motor original se reintroducirá en la Fase 4, con pruebas
  de ablación que demuestren que ayuda. Hoy solo cambian los pesos, no la topología.
- La reproducibilidad es exacta en la misma plataforma/compilador (el RNG es propio; las tablas
  de decaimiento usan `std::exp`).

## Ruta

1. ✅ Núcleo + entorno + pruebas (esto).
2. Robustez del aprendizaje: calibración de ganancia, varianza entre semillas, medir
   selectividad de neuronas ocultas.
3. Entornos más ricos (tareas con memoria, varias tareas).
4. Plasticidad estructural + medición de modularidad y ablaciones.
5. Evolución de meta-parámetros (bucle externo).
6. Puente a UE5 (sensores/motores) y habilidades de agente.


## Skill Lab — Fase 2.0

Skill Lab mantiene el cerebro 2.1 como línea base y añade cuatro tareas con una interfaz sensorial común de 8 canales: `navigate`, `avoid`, `collect_return` y `moving_hazard`. Entrena en secuencia y, después de cada etapa, evalúa copias congeladas del cerebro en **todas** las tareas para medir adquisición, transferencia y retención. También puede registrar una política aleatoria de referencia.

### Comparación del tamaño de la población oculta

`drhen_lab --size-compare DIR` ejecuta una prueba pareada solo en `navigate`: por defecto compara
40E/10I frente a 240E/60I durante 200 episodios por modelo. Ambos grupos comparten la misma
semilla y la misma secuencia de mapas; conservan redes, RNG de agente y aprendizaje independientes.
La plasticidad sináptica ordinaria permanece activa, mientras que la plasticidad estructural
(crecimiento y poda) se desactiva para aislar el efecto del tamaño. El orden de ejecución se alterna
por episodio. Se generan curvas móviles, métricas por episodio, resultados pareados, resumen,
manifiesto y los dos cerebros finales. Una sola semilla es exploratoria; para una conclusión robusta
hay que repetir con varias semillas (`--seed-start`) y comparar la variación entre ejecuciones.

La evaluación congelada conserva la dinámica de membrana y propagación de spikes, pero desactiva cambios de pesos, STDP/elegibilidad, homeostasis, estructura y predictor de recompensa. Se evalúa una copia del cerebro, por lo que la fase de prueba no contamina el entrenamiento.

Documentación: [`docs/phase2_0_skill_lab.md`](docs/phase2_0_skill_lab.md).

Prueba rápida: `./build/drhen_lab --seeds 2 --train-episodes 120 --eval-episodes 40 --report-every 40 --curve-eval-episodes 20`.

Experimento de referencia: `./build/drhen_lab --seeds 10 --train-episodes 500 --eval-episodes 150 --report-every 100 --curve-eval-episodes 50 --csv reports/phase2_0_skill_matrix.csv`. Los resultados iniciales están en `reports/phase2_0_summary.md`.

Limitación deliberada: el primer laboratorio usa una cuadrícula abierta sin paredes internas y tareas con objetivo/peligro direccionales. Todavía no demuestra memoria episódica, exploración ni planificación de larga duración. Estas tareas se añadirán después de validar la línea base y las métricas.

## Visualizador interactivo — Skill Lab 2.4

En Windows x64 con MSVC se incluye `drhen_visualizer`, una aplicación SFML 3.1 + Dear ImGui
(docking) inspirada en la organización visual de PaperyEngine. El visualizador es una capa de
presentación: observa y controla `SkillWorld`/`Agent`, pero no decide acciones ni sustituye la
lógica neuronal. El `SteeringSystem` de PaperyEngine no se utiliza para evitar contaminar los
experimentos.

### Requisitos y compilación en Windows 11

- Visual Studio 2022 Community (o Build Tools) con **Desarrollo para el escritorio con C++**.
- MSVC x64, Windows 10/11 SDK y CMake.
- Las dependencias gráficas SFML 3.1.0, Dear ImGui (docking) e ImGui-SFML están incluidas en
  `ThirdParties/`; no hace falta instalar vcpkg ni descargar paquetes adicionales.

Desde **Developer PowerShell for VS 2022**, en la raíz del proyecto:

```powershell
cmake -S . -B build -A x64 -DDRHEN_BUILD_VISUALIZER=ON
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure -E learning_tests
.\build\Release\drhen_visualizer.exe
```

El paquete gráfico precompilado está preparado para Windows x64/MSVC. En otras plataformas el
núcleo y el laboratorio de consola siguen disponibles con `-DDRHEN_BUILD_VISUALIZER=OFF`.

### Controles de la interfaz

- **Entrenar tarea actual**: entrena el cerebro en la tarea seleccionada.
- **Iniciar curriculum**: recorre navegación, evasión, recolección/regreso y peligro móvil con
  el mismo cerebro.
- **Pausar/Reanudar** y **Un paso**: permiten inspeccionar decisiones individuales.
- **Reset episodio**: reinicia el mundo, conserva el cerebro.
- **Nuevo cerebro**: solicita confirmación, conserva el informe anterior y crea un agente nuevo.
- **Evaluar (50 episodios)**: evalúa una copia congelada del cerebro; no actualiza sus pesos.
- **Guardar cerebro**: guarda el estado de `Network` en `reports/drhen_visual_brain.bin`.
- **Guardar informe**: fuerza el vaciado de los CSV y actualiza `summary.md`; también hay guardado final automático al completar una tarea individual o el currículo.
- **Barra superior**: ofrece accesos permanentes a crear/guardar y restablecer los paneles.
- **Distribución inicial**: acomoda entorno y controles a la izquierda, red y métricas al centro, modelos y herramientas secundarias a la derecha. `Restablecer paneles` recupera el layout base; el layout elegido se conserva en `imgui.ini`.
- **Decisiones por frame**: controla cuántas decisiones se ejecutan por cuadro de pantalla.
- **Episodios por tarea/etapa**: controla la duración del entrenamiento individual o de cada etapa del currículo; al alcanzar el límite se guarda el informe final automáticamente.
- **Aprendizaje activo**: permite detener los cambios de aprendizaje manteniendo la simulación.

Paneles acoplables: entorno, controles, rendimiento/actividad, curvas de aprendizaje, red neuronal,
comparador A/B, diagnóstico neuronal, inspector de neuronas, monitor raster de spikes y registro de eventos.
Cada campaña crea su propia carpeta `reports/experiment_YYYYMMDD_HHMMSS/` con `episodes.csv`,
`spikes.csv`, `experiment_manifest.json` y `summary.md`, por lo que las sesiones quedan separadas.

### Límites de esta primera integración visual

- Es una cuadrícula 8×8; todavía no incorpora paredes internas ni un editor de escenarios.
- El visualizador muestra la actividad y las conexiones actuales, y permite comparar las instantáneas A/B; aún no presenta una animación temporal detallada de cada potencial de membrana.
- Guardar desde la interfaz persiste `Network`, no todo el estado de `Agent` (RNG, predictor de
  recompensa y estadísticas). No equivale a guardar una sesión completa reanudable.
- La compilación headless se verificó en Linux. El ejecutable gráfico requiere validar compilación
  y ejecución en Windows 11/MSVC, porque las bibliotecas gráficas incluidas son binarios Windows.
- PaperyEngine se utilizó como referencia de arquitectura y como origen del stack gráfico
  empaquetado (SFML 3.1, ImGui docking e ImGui-SFML). No se importó su aplicación completa ni su
  SteeringSystem: la lógica de movimiento debe seguir perteneciendo a DRHEN.

## Skill Lab 2.2 — comparar modelos

El visualizador incluye un panel **Comparador de modelos** para cargar dos archivos de cerebro
`.bin` DRHN v5 y evaluarlos congelados en las cuatro tareas bajo las mismas semillas de entorno.
Permite comparar redes con distintos tamaños de pool oculto siempre que conserven el contrato de
8 entradas, 4 acciones y el orden Input -> Hidden E/I -> Output. También se añadió el panel
**Diagnóstico neuronal**, con histogramas de tasas de disparo y pesos, saturación y contadores de
crecimiento/poda. Consulta `docs/papery_engine_visualizer.md` para sus límites y uso.

## Skill Lab 2.3

La versión 2.3 añade sesiones de experimento con manifiesto JSON, CSV por episodio, registro temporal de spikes, resumen Markdown, exportación de comparativas A/B, monitor raster de spikes y controles de condiciones del sandbox. Consulta `docs/skill_lab_2_3_release_notes.md` para el esquema de informes y las limitaciones conocidas.

## Skill Lab 2.4 — interfaz y modelos

La versión 2.4 añade una barra superior permanente, confirmación al crear cerebros, guardado manual/final de informes, finalización automática por cantidad de episodios, distribución inicial restaurable y selección de los modelos A/B cargados dentro del visor de redes. Las instantáneas A/B son de solo lectura; el cerebro activo muestra la actividad y los cambios de pesos en vivo. Consulta `docs/skill_lab_2_4_release_notes.md` para detalles y límites.


## Skill Lab 2.5 — explorador y trazabilidad comparativa

- El panel de exploración permite seleccionar el cerebro activo o las instantáneas A/B, inspeccionar una neurona por ID y consultar hasta 10 sinapsis entrantes y salientes con peso, signo funcional (E/I) y estado plástico/fijo.
- El comparador A/B sigue siendo una evaluación congelada: cargar dos modelos no inicia entrenamiento. El entrenamiento de la interfaz 2.4 sigue actuando únicamente sobre el cerebro activo; el entrenamiento paralelo independiente de A y B queda como siguiente ampliación, porque requiere contextos de agente/mundo separados y registros de experimento por modelo.
- Cada comparación genera ahora una carpeta `reports/comparison_YYYYMMDD_HHMMSS/` con `comparison.csv`, `summary.md` y `comparison_manifest.json`, incluyendo rutas de modelos, episodios por tarea, semilla base y modo de evaluación.
- A/B continúan siendo instantáneas al cargarse; sus estadísticas y conexiones se pueden inspeccionar, pero no muestran actividad temporal en vivo ni se modifican durante la comparación.

En Skill Lab 2.5 las funciones de exploración todavía eran de solo lectura; la evolución estructural se incorpora en DRHEN v6, descrito a continuación.

## Skill Lab 2.6 — entrenamiento paralelo A/B

El panel **Entrenamiento paralelo A/B** permite entrenar de forma independiente los dos modelos cargados en el comparador. Cada slot tiene su propio agente, red, mundo, semilla neuronal, contador y pausa/reanudación. Para comparabilidad, A y B usan la misma semilla de entorno y la misma tarea seleccionada al iniciar; no comparten pesos ni estado interno. Al completar el límite de episodios, cada cerebro sobrescribe el archivo `.bin` de su slot y genera un informe en `reports/parallel_.../` (`episodes.csv` y `summary.md`). Después se puede ejecutar la evaluación congelada **Comparar A vs B** para comparar las redes resultantes en las cuatro tareas.

Límite: esta primera modalidad paralela entrena una tarea por ejecución de cada slot; el currículo independiente A/B queda para una fase posterior. No cargues A y B desde el mismo archivo si deseas entrenarlos por separado: el laboratorio bloquea ese caso para evitar sobrescrituras.


## DRHEN v6 Evolutivo

DRHEN v6 desacopla el tipo neuronal de la estructura de la red. `NeuronTypeRegistry`
registra LIF y ALIF mediante descriptores de dinámica; cada neurona conserva UID, tipo,
parámetros particulares, estado de adaptación, rol, capa, edad y contadores estructurales.
La topología puede crecer o perder unidades sin reutilizar IDs: las neuronas podadas quedan
como slots inactivos para conservar referencias históricas.

La persistencia escribe DRHN v6. `Network::load` continúa aceptando archivos DRHN v5:
se migran a neuronas LIF con UID determinista, estado adaptativo cero y metadatos nuevos
inicializados. Guardar un cerebro migrado produce un archivo v6. El bloque binario `Params`
no se amplió para no alterar el layout v5; la configuración evolutiva vive en `EvolutionConfig`.

El evaluador calcula `G = w_e E + w_s S + w_c C + w_p P` por ventanas de episodios:
error persistente, saturación neuronal, competencia temporal y estancamiento. El crecimiento
requiere `G >= g_threshold` durante `required_consecutive` ventanas y señal de estancamiento
funcional de STDP/dopamina. La sinaptogénesis emplea coactivación temporal y limita fan-in,
fan-out y el presupuesto total; la neurogénesis crea neuronas ocultas excitatorias ALIF y
las conecta a socios correlacionados. La neurogénesis inhibitoria está deshabilitada.

La poda protege los nodos I/O y los atajos directos Input->Output; conserva conexiones
consolidadas y los mínimos de conectividad. La poda neuronal aplica únicamente a neuronas
excitatorias ocultas inactivas, de edad suficiente y si su eliminación no rompe conexiones
protegidas ni el mínimo de población oculta.

### Experimento A/B/C/D

`drhen_train` y `drhen_lab` admiten un modo comparativo de cuatro grupos en `SkillWorld`:

```bash
./build/drhen_train --abcd reports/abcd --abcd-episodes 500 --retention-episodes 100 --seed 1
./build/drhen_lab --abcd reports/abcd_lab --abcd-episodes 500 --retention-episodes 100 --seed-start 1
```

- A: STDP + dopamina, topología fija (línea base funcional v5).
- B: poda sináptica y neuronal solamente.
- C: sinaptogénesis y neurogénesis solamente.
- D: crecimiento y poda completos.

Los cuatro grupos parten de una copia de la misma red inicial y ejecutan episodios en lockstep,
con semillas de mundo emparejadas por tarea y RNG neuronal independiente. Se generan CSV por
episodio, `comparison.csv`, `retention.csv`, `summary.md`, manifiesto y cuatro modelos v6.
La velocidad de aprendizaje se define como el primer episodio en que la ventana móvil de 50
episodios alcanza al menos 80% de éxito. La memoria estimada se informa por separado del tamaño
real de cada archivo serializado.

El visualizador añade el panel `DRHN v6 | Regulador evolutivo` para configurar poda,
sinaptogénesis, neurogénesis, umbral G, ventanas e intervalo estructural. El explorador dibuja
las neuronas nacidas en una banda dinámica, oculta slots podados y distingue por separado
nacimientos/muertes neuronales de sinapsis creadas/podadas.

**Límites experimentales:** la puntuación de competencia C es un proxy de co-disparo por tick,
no una medida semántica de competencia representacional. La detección de estancamiento es una
heurística basada en variación de la tasa de éxito y magnitud de cambio sináptico. La estimación
de memoria (160 bytes por neurona y 64 bytes por sinapsis) es aproximada; el tamaño de archivo es exacto.
La visualización gráfica y ejecución MSVC requieren validación en Windows.

## DRHEN v6.1 — Growth Lab y observabilidad

El botón **Nuevo cerebro** permite ajustar cuántas neuronas ocultas excitatorias e inhibitorias tendrá la topología inicial. Cada creación avanza la semilla y la generación del cerebro, reinicia la sesión experimental sin borrar su informe anterior y muestra la nueva población en el panel. En el mapa neuronal se puede hacer clic sobre una neurona para seleccionarla y abrir su ficha en el explorador.

El panel evolutivo mantiene el modo conservador G + estancamiento STDP y añade **Activar prueba exploratoria de crecimiento**. Este modo omite G para facilitar pruebas, pero limita la expansión a 32 slots neuronales y 1,024 sinapsis vivas adicionales, con un intervalo mínimo de 512 ticks, hasta 1 nacimiento y 4 sinapsis por evento. Continúan activos los filtros de coactividad, límites de conexiones y protección I/O. Se puede volver al modo conservador con **Restaurar puerta G**.

Los informes de entrenamiento incluyen `structural_events.csv` con cada nacimiento, muerte, creación y poda identificada por UID, y `episodes.csv` con contadores y telemetría G/E/S/C/P por episodio. Los ensayos A/B/C/D generan registros estructurales separados por grupo (`structural_events_A.csv` ... `structural_events_D.csv`). El modo de crecimiento conservador sigue siendo el predeterminado para CLI; usa `--growth-exploratory` en `drhen_train` o `drhen_lab` para un ensayo controlado con la puerta G omitida.

Consulta `docs/drhen_v6_1_growth_lab.md` para los presupuestos, el protocolo y una prueba de humo incluida en `reports/growth_exploratory_smoke/`.

## DRHEN v6.1.1 — Correcciones del creador y adaptador Skill Lab

- El diálogo **Nuevo cerebro** ahora se abre desde un único contexto de ImGui para evitar el desacople de IDs entre la barra principal, el panel de control y el modal.
- La configuración permite reducir/aumentar excitatorias e inhibitorias ocultas mediante sliders y entrada numérica exacta, y presenta un resumen de topología, neuronas, sinapsis esperadas y semilla.
- Al crear, el cerebro se convierte en el agente activo, se guarda en `models/` y ocupa automáticamente el primer slot A/B libre. Si ambos están ocupados, se solicita elegir cuál reemplazar. No se reemplaza un slot con entrenamiento paralelo activo.
- `infer_skill_topology()` reconoce la topología inicial del Skill Lab y acepta neuronas `Hidden/E` añadidas por neurogénesis, incluidas las que fueron podadas y conservan su slot histórico.
- Las pruebas cubren seis modelos incluidos (Skill Lab base y grupos A/B/C/D evolutivos), la reconstrucción del contrato del agente y la persistencia de neuronas nacidas/podadas.

Consulta `docs/drhen_v6_1_1_skill_lab_fixes.md` para los detalles de integración.


## DRHEN v6.1.2 — Experimento de autorregulación del tamaño

`drhen_lab --size-evolution DIR` compara poblaciones pequeñas, intermedias y grandes durante navegación, con semillas ambientales emparejadas. Los tres grupos usan la misma política `StructuralFull`: sinaptogénesis, neurogénesis excitatoria, poda sináptica y poda neuronal. En modo normal, la puerta G debe autorizar el crecimiento; `--growth-exploratory` omite G como control diagnóstico, pero conserva filtros de coactividad y presupuestos.

La salida registra por episodio tamaño de población, sinapsis, G, autorización, estancamiento y rendimiento; además conserva eventos estructurales con UID y tick, resultados por semilla, agregados media/desviación estándar y modelos finales. El informe del ensayo incluido está en `docs/size_evolution_hypothesis.md`, con resultados de cinco semillas para los dos modos. En la prueba conservadora G no autorizó crecimiento; en el control exploratorio hubo nacimientos y podas, pero la poda superó los nacimientos en los tres tamaños. No se encontró una población neuronal común en 200 episodios.

## Resource Profiler (v5)

El ejecutable `drhen_profile` mide tamaño exacto en disco, memoria interna estimada por componente, Working Set del proceso y coste de `Network::tick`. La v5 conserva la comparación emparejada de v4: inferencia y entrenamiento parten de copias del mismo checkpoint canónico, incluyendo pesos, estados neuronales, trazas y RNG; las copias se hacen fuera de los intervalos cronometrados y el orden de medición se alterna. Además corrige la contabilidad temporal: `Agent::act` y `Agent::reward` se cronometran por separado, la suma de ambos forma el coste total y la telemetría del perfilador se mide aparte como `profiler_activity_accounting`. Se mantienen spikes, visitas sinápticas y recorridos STDP. Consulta `docs/resource_profiler_v5.md` y `docs/resource_profiler_v5_release_notes.md` para conocer el método, sus supuestos y límites.

```powershell
# Perfil de Network
.\build\Release\drhen_profile.exe .\reports\model_a.bin --ticks 20000 --out .\reports\profile_model_a

# Perfil de Network + Agent + actividad neuronal/sináptica
.\build\Release\drhen_profile.exe .\reports\model_a.bin --ticks 20000 --agent-decisions 1000 --out .\reports\profile_model_a_agent_1000
```

## Resource Profiler v6 — episodios persistentes

La v6 añade `drhen_episode_profile`, que compara una trayectoria de inferencia congelada con otra de entrenamiento continuo sobre episodios reales de SkillWorld. Ambos agentes parten del mismo cerebro y semilla; cada pareja de episodios utiliza la misma semilla de mundo y el orden de ejecución se alterna.

```powershell
.\build\Release\drhen_episode_profile.exe .\reports\model_a.bin `
  --episodes 30 --task navigate --max-steps 60 `
  --out .\reports\episodes_model_a_navigate_01
```

Tareas: `navigate`, `avoid`, `collect_return`, `moving_hazard`. Cada ejecución genera `skill_episodes.csv`, `skill_decisions.csv`, `skill_episode_summary.json` y `summary.md`. El perfilador rechaza una carpeta de salida no vacía para proteger los informes existentes. CTest incluye pruebas de integración para las cuatro tareas.

Documentación: [`docs/resource_profiler_v6.md`](docs/resource_profiler_v6.md).

## DRHN v7 — Retardos sinápticos (Neural Architecture Lab, paso 1)

Cada sinapsis tiene ahora un retardo de transmisión de 1 a 255 ticks y un byte de compartimento
reservado para dendritas (solo `0` = soma por ahora). STDP compara el spike postsináptico con el
momento de **llegada**, y los spikes en tránsito se guardan con el cerebro. `Network::load` lee
DRHN v5, v6 y v7; `save` escribe v7. Con todos los retardos en 1 la dinámica es idéntica a v6.1.2
(verificado con huellas de spikes y con el CSV de `drhen_lab`). `TopologySpec` admite rangos de
retardo por proyección (`delay_in_hid_*`, `delay_hid_hid_*`, `delay_hid_out_*`).

Detalles, semántica exacta y límites: [`docs/drhn_v7_synaptic_delays.md`](docs/drhn_v7_synaptic_delays.md).

## DRHEN Neural Architecture Lab — Fase 1

`drhen_arch_lab` compara arquitecturas neuronales con el mismo protocolo: mismas tareas, mismo
cableado inicial, mismas semillas de entorno, evaluación congelada con ruido en los pulsos y
varias réplicas. Cada arquitectura es una combinación explícita de **codificación de entrada**,
**red** (incluidos los retardos v7) y **decodificación de salida**: `baseline`, `binary_pulse`,
`temporal_pulse` y las ablaciones `delays_only` y `first_spike_only`. Como punto de control hay
dos cerebros sin pulsos con neuronas tipo LLM (`ann_counts`, `ann_raster`: LayerNorm → Linear →
GELU → Linear, actor-crítico con Adam) que leen los mismos pulsos y aprenden de la misma recompensa. El Baseline del laboratorio
reproduce al `Agent` original bit a bit (prueba automática y `--verify-baseline`); el núcleo no
se modificó en esta fase.

Tareas: las cuatro de SkillWorld, lógicas (`not`, `and`, `or`, `nand`, `xor`, `xor_and`) y
temporales (`temporal_order`, `temporal_interval`).

```bash
./build/drhen_arch_lab --verify-baseline
./build/drhen_arch_lab --out reports/arch_lab_phase1 --tasks all --seeds 5 \
    --archs baseline,binary_pulse,temporal_pulse,delays_only,first_spike_only,ann_counts,ann_raster
```

Paso 1 de mejora: capa de lectura entrenada (`readout_plastic`, `readout_reservoir`),
entrenamiento con ruido (`*_noisytrain`), ajustes por arquitectura (`--arch-override`) y ajuste con
presupuesto igual (`scripts/tune_architectures.py`). Resultados en `reports/arch_lab_step1`.
Paso 2: lectura por tramos de la ventana (`readout_binned`, `readout_binned_delays`, ajuste `bins`).
Resultados en `reports/arch_lab_step2`.
Paso 3: estabilización (`stab_entropy`, `stab_lrdecay`, `stab_netanneal`, `stab_all`; ajustes
`entropy`, `decay`, `anneal`) y `scripts/stability_report.py`. Resultados en
`reports/arch_lab_step3` y confirmación con 20 semillas en `reports/arch_lab_step3_confirm`.
Paso 4: e-prop (`eprop_symmetric`, `eprop_random`; ajustes `eprop_lr`, `eprop_adam`) y ganchos en
`Network` para reglas externas (`adjust_weight`, `normalize_plastic_inputs`, `effective_threshold`).
Resultados en `reports/arch_lab_step4` y `reports/arch_lab_step4_confirm` (20 semillas, con el piso
de la red sin aprender).
Paso 5: e-prop supervisado (`eprop_sup_symmetric`, `eprop_sup_random`; ajuste `eprop_sup`): la red recibe el
error exacto contra la acción correcta (tareas de 2 acciones). Resultados en `reports/arch_lab_step5_confirm`
(20 semillas, 3 tareas) y `reports/arch_lab_step5_tuning`.
Paso 6: predicción del siguiente carácter (`nextchar`, `nextchar3`; `--language-reference` imprime los techos de
n-grama; `IBrain::policy()` y columna `eval_clean_bits`). Resultados en `reports/arch_lab_step6`.
Paso 7: costo real a igual precisión (`drhen_cost_bench`, `FrozenEventNet`, ajuste `events=1`, control
`ann_times`). Resultados en `reports/arch_lab_step7_cost`.

Diseño, garantías y métricas: [`docs/neural_architecture_lab.md`](docs/neural_architecture_lab.md).

Plan de diseño siguiente (sin código aún): agente local con memoria externa, expertos pequeños y
experimentos de retención y de capacidad de hechos en el laboratorio:
[`docs/plan_agente_expertos.md`](docs/plan_agente_expertos.md).

## v9.0: rama SSM, paso 1

Bloque SSM selectivo estilo Mamba-2 con recurrencia secuencial, forward y backward manuales y 7 pruebas (gradientes en doble precisión, causalidad, dualidad matricial). Ver `docs/ssm_paso1.md`.

## v9.1: rama SSM, paso 2

SSM selectivo (modelo de lenguaje `SSMLM`) frente a TinyGPT y GRU con parámetros casi iguales, en modelado de caracteres y en copia con retardos 4, 16 y 48. TinyGPT resuelve la copia en todos los retardos; el SSM pierde en el retardo 48 (exactitud por símbolo 0.85 ± 0.12). Ver `docs/ssm_paso2.md` y `reports/ssm_bench/`.
