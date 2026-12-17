# D.R.H.E.N. Skill Lab 2.2 — Visualizador interactivo

## Propósito

Este módulo añade una ventana gráfica al Skill Lab. Su función es representar el mundo, exponer
controles experimentales y permitir inspeccionar actividad y conexiones neuronales. No toma
acciones por el agente y no modifica las reglas de `SkillWorld`.

## Arquitectura

```text
DRHEN Core (Network)
        ↑
Agent + SkillWorld (drhen_sim)
        ↑ estado / controles
DRHEN Visualizer (SFML 3.1 + Dear ImGui + ImGui-SFML)
```

Se tomó PaperyEngine como referencia para SFML 3.1, el uso de Dear ImGui con docking, el enfoque
de paneles de inspección y la separación entre simulación y presentación. No se enlazó la
aplicación PaperyEngine completa: su proyecto original está organizado como una aplicación de
Visual Studio, no como una biblioteca CMake independiente. Tampoco se reutiliza su
`SteeringSystem`; sus decisiones programadas falsearían las mediciones del agente neuronal.

## Compilación en Windows 11

1. Instala Visual Studio 2022 Community o Build Tools con la carga **Desarrollo para el escritorio
   con C++**. Incluye MSVC x64, Windows SDK y CMake.
2. Extrae el ZIP completo en una ruta sencilla, por ejemplo `C:\DRHEN\drhen_skill_lab_2_1_visual`.
3. Abre **Developer PowerShell for VS 2022**.
4. Ejecuta desde la raíz del proyecto:

```powershell
cmake -S . -B build -A x64 -DDRHEN_BUILD_VISUALIZER=ON
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure -E learning_tests
.\build\Release\drhen_visualizer.exe
```

El paquete contiene dependencias para Windows x64/MSVC: SFML 3.1.0, Dear ImGui (docking) e
ImGui-SFML. No requiere vcpkg. El núcleo de consola sigue compilando en otros sistemas con
`-DDRHEN_BUILD_VISUALIZER=OFF`.

## Interfaz

### Entorno | Sandbox

Muestra la cuadrícula 8×8, agente, objetivo, peligro, origen (en `collect_return`), recorrido
reciente, acción y recompensa del último paso.

### Control de entrenamiento

- **Pausar/Reanudar**: detiene o continúa la ejecución automática.
- **Un paso**: ejecuta una decisión del agente.
- **Reset episodio**: reinicia la situación actual y conserva el cerebro.
- **Entrenar tarea actual**: entrena solo la tarea seleccionada.
- **Iniciar curriculum**: entrena las cuatro tareas secuencialmente con el mismo agente.
- **Nuevo cerebro**: reinicia pesos, topología inicial, contadores y mundo.
- **Evaluar (50 episodios)**: evalúa una copia del cerebro con aprendizaje desactivado.
- **Guardar cerebro**: guarda `Network` como `reports/drhen_visual_brain.bin`.
- **Decisiones por frame**: cantidad de decisiones de simulación por cuadro de pantalla.
- **Episodios por etapa**: duración de cada etapa del currículo.
- **Aprendizaje activo**: activa/desactiva el mecanismo de aprendizaje sin apagar la simulación.

### Rendimiento y actividad

Muestra episodios, éxitos, peligros, timeouts, tasa global y tasa de la tarea actual. La tasa global
mezcla tareas del currículo, así que debe interpretarse junto con las métricas por tarea.
También muestra los spikes de los cuatro grupos de salida y actividad neuronal agregada.

### Curvas de aprendizaje

Muestra la ventana reciente de éxito y recompensa. Se reinicia al cambiar de tarea para no
superponer curvas de objetivos diferentes.

### Red neuronal e inspector

Representa las neuronas según la capa/rol y las conexiones conocidas. Las conexiones activas en
el último tick se resaltan. El inspector permite seleccionar un ID y consultar rol, capa, potencial,
umbral, frecuencia estimada, spikes acumulados y conexiones entrantes/salientes.

### Registro de eventos

Muestra cambios de tarea, episodios terminados, evaluaciones, guardados y estado del currículo.

## Archivos de salida

- `reports/visualizer_episodes.csv`: una fila por episodio interactivo. Se abre en modo append.
- `reports/drhen_visual_brain.bin`: pesos y estado neuronal de `Network`.

Antes de una campaña nueva, mueve o renombra `visualizer_episodes.csv` si necesitas un CSV limpio.
El archivo de cerebro no guarda el estado completo del `Agent`; es una instantánea neuronal, no un
checkpoint de reanudación exacta.

## Estado de validación

- El núcleo, los ejecutables headless y las pruebas rápidas se compilaron en Linux con el visualizador
  desactivado.
- Las suites rápidas (`core_tests`, `env_tests`, `skill_world_tests`, `inference_tests`) pasaron.
- `learning_tests` excedió el límite de ejecución de 300 segundos en este entorno. No se marca como
  aprobada en esta validación.
- No se compiló ni ejecutó la interfaz gráfica aquí: las dependencias SFML incluidas son binarios
  Windows/MSVC. La compilación y el primer arranque gráfico deben verificarse en Windows 11.

## Próximas extensiones visuales

1. Paredes internas y editor de mapas.
2. Controles de cámara y zoom dedicados.
3. Visualización temporal de spikes y potenciales por neurona.
4. Historial de episodios y comparación de semillas.
5. Inspector de módulos, crecimiento y poda cuando esos mecanismos se activen.

## Skill Lab 2.2 — comparación de cerebros y diagnóstico

El panel **Comparador de modelos** permite cargar dos archivos de cerebro `.bin` (formato DRHN
v5), inspeccionar su tamaño, cantidad de sinapsis, pesos medios y parámetros principales, y
compararlos en las cuatro tareas. Ambos se evalúan congelados, con el mismo número de episodios,
las mismas semillas de entorno y el mismo contrato de sensores/acciones. El resultado muestra
éxito por tarea y diferencia B-A en puntos porcentuales.

El adaptador actual infiere la topología desde roles y capas guardados. Acepta variantes de tamaño
del pool oculto y del grupo de salida siempre que mantengan 8 entradas, 4 acciones y la organización
Input -> Hidden E/I -> Output del Skill Lab. No acepta por ahora otros formatos binarios, modelos
con distinto número de sensores/acciones ni tipos neuronales que no estén representados en DRHN v5.
El archivo `.bin` contiene la red y sus parámetros, pero no todo el `AgentConfig`; por ello la
comparación reconstruye los valores estándar del agente y sustituye los parámetros/topología
recuperados. Las diferencias de `window_ticks`, codificación sensorial o política de acción no se
pueden recuperar de un `.bin` antiguo y deben mantenerse iguales para una comparación justa.

El panel **Diagnóstico neuronal** añade histogramas de frecuencia de disparo de neuronas ocultas
y distribución de pesos sinápticos, además de sinapsis plásticas, saturación, conexiones crecidas
y podadas.

### Cómo comparar

1. Guarda dos cerebros desde la aplicación (usa copias con nombres distintos; el botón actual
   guarda `reports/drhen_visual_brain.bin`). También puedes usar archivos `.bin` creados por
   `drhen_train --save`.
2. En **Comparador de modelos**, introduce la ruta de cada archivo en A y B.
3. Pulsa **Cargar A** y **Cargar B**.
4. Elige episodios por tarea y pulsa **Comparar A vs B**.
5. Lee el delta B-A en puntos porcentuales. Para resultados formales, repite con más semillas y
   usa la herramienta headless `drhen_lab`/`drhen_bench`; la comparación visual es diagnóstica.

La evaluación no actualiza pesos ni guarda cambios en los archivos cargados.

El campo **Ruta para guardar cerebro** permite guardar snapshots con nombres distintos, por

 ejemplo `reports/drhen_lif_120.bin` y `reports/drhen_lif_240.bin`, sin sobrescribir el anterior.
