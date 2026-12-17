# DRHEN v6.1.1 — Correcciones del creador y adaptador Skill Lab

## Problemas corregidos

### 1. El botón Nuevo cerebro no abría la ventana

Las llamadas `OpenPopup()` se hacían desde ventanas distintas (barra principal o panel de control) de aquella donde se ejecutaba `BeginPopupModal()`. Dear ImGui asocia los popups con el ID stack activo; por eso podía no mostrarse el diálogo. Ahora el botón solo solicita la apertura y `OpenPopup()` se ejecuta inmediatamente antes de `BeginPopupModal()` en el mismo contexto.

### 2. El adaptador rechazaba modelos que habían crecido o podado neuronas

La topología inicial del Skill Lab mantiene los puertos en el orden `Input -> Hidden-E -> Hidden-I/WTA -> Output`. La neurogénesis añade neuronas `Hidden/E` al final y la poda conserva el slot como tombstone. El adaptador anterior contaba todas las neuronas ocultas y exigía que `layout.total()` fuera igual a `neuron_count()`, por lo que rechazaba modelos DRHN v6 legítimos.

Ahora `drhen::infer_skill_topology()` reconstruye exclusivamente la plantilla inicial de puertos y acepta un sufijo de neuronas `Hidden/E` añadidas por neurogénesis, vivas o podadas. No desplaza los índices de entrada/salida ni cuenta los nacimientos como parte de la población oculta inicial.

### 3. Creación de cerebro configurable y asignación A/B

El diálogo muestra:

- Neuronas ocultas excitatorias e inhibitorias, con controles deslizantes e introducción numérica exacta.
- Entradas, salidas, grupos de acción e interneuronas WTA.
- Total inicial de neuronas.
- Estimación de sinapsis (el cableado se genera probabilísticamente, por lo que el número real varía).
- Semilla nueva.
- Destino de asignación A/B.

El nuevo cerebro se convierte en el agente activo, se guarda en `models/` y se carga como instantánea en el primer slot disponible. Si A y B están ocupados, el diálogo exige elegir cuál reemplazar. No se permite reemplazar un slot cuyo entrenamiento paralelo siga ejecutándose.

## Pruebas añadidas

- Topología Skill Lab con neuronas nuevas al final.
- Poda/tombstone y serialización DRHN v6.
- Carga, inferencia y una decisión de prueba del agente para los seis modelos de ejemplo (A/B base y grupos A/B/C/D evolutivos).
- 43 pruebas del núcleo y cuatro suites rápidas de CTest aprobadas.
- Comprobación sintáctica C++20 del visualizador con las cabeceras SFML/ImGui incluidas.

La ejecución gráfica interactiva y el enlace final de SFML/ImGui en Windows 11/MSVC no se han podido ejecutar en este entorno Linux; deben comprobarse en el equipo Windows donde se usa Skill Lab.

La creación de un cerebro sigue conservando el informe de la sesión activa anterior antes de sustituir al agente.
