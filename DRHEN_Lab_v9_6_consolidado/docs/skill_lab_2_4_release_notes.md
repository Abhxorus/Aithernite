# D.R.H.E.N. Skill Lab 2.4 — interfaz y sesiones

## Objetivo

Hacer que la observación y gestión de los cerebros sea más accesible sin cambiar la dinámica neuronal, el algoritmo de aprendizaje ni el contrato sensorial del Skill Lab.

## Cambios

- **Barra de acciones permanente**: crear un cerebro, guardar el cerebro activo, guardar el informe y restaurar la distribución de paneles están disponibles en la parte superior de la ventana.
- **Nuevo cerebro protegido**: la acción pide confirmación y conserva el informe de la sesión anterior antes de iniciar otra.
- **Informes manuales y automáticos**: el botón `Guardar informe` vuelca los registros y actualiza `summary.md`. El resumen también se actualiza al completar episodios. Al terminar el número configurado de episodios de una tarea individual o al completar las cuatro etapas del currículo, la sesión queda marcada como finalizada y se guarda el informe final.
- **Sesiones separadas**: al iniciar una nueva campaña después de finalizar la anterior, se crea una nueva carpeta `experiment_YYYYMMDD_HHMMSS` y se reinician las métricas de sesión, conservando los pesos aprendidos del cerebro cuando se continúa con el mismo agente.
- **Visor de modelos A/B**: la red neuronal permite alternar entre el cerebro activo y los modelos A/B cargados desde disco. Los modelos cargados muestran su estructura y pesos como instantáneas; no representan spikes en vivo ni se modifican durante esa visualización.
- **Evolución de conexiones más legible**: el grosor e intensidad de las sinapsis representan la magnitud de sus pesos; las conexiones asociadas a spikes recientes del cerebro activo se resaltan. El panel también muestra sinapsis vivas, pesos medios, conexiones plásticas y contadores de crecimiento/poda.
- **Distribución inicial de paneles**: al abrir por primera vez se genera una disposición organizada en tres zonas. Los paneles secundarios comparten pestañas para reducir el amontonamiento. `Restablecer paneles` permite recuperar esta distribución cuando el usuario los mueve o acopla manualmente. ImGui conserva la distribución elegida al cerrar la aplicación.

## Comportamiento de la duración del entrenamiento

El control `Episodios por etapa` marca ahora el límite de una tarea individual y de cada etapa del currículo. Al alcanzar ese límite, la tarea individual termina automáticamente o el currículo avanza a la siguiente etapa. La pausa manual no se considera finalización: el informe puede guardarse con el botón superior en cualquier momento.

## Límites

- Los modelos A/B se visualizan como archivos cargados de solo lectura. Para observar aprendizaje en tiempo real, se debe seleccionar `Cerebro en entrenamiento`.
- La visualización puede representar crecimiento y poda si esos procesos están activados en los parámetros del cerebro. La configuración predeterminada actual mantiene `Params::structural = 0`, por lo que no crea ni elimina sinapsis estructuralmente; sí permite observar la evolución de los pesos plásticos.
- `Guardar cerebro` persiste el estado de `Network`. No guarda el mundo, el agente completo ni el progreso de la sesión como checkpoint reanudable.
- El layout y la compilación final del ejecutable gráfico deben validarse en Windows 11/MSVC, que es la plataforma para la que se empaquetaron los binarios SFML incluidos.

## Validación realizada

- Compilación C++20 del núcleo, simulador y herramientas headless.
- `core_tests`, `env_tests`, `skill_world_tests` e `inference_tests`: 4/4 suites aprobadas.
- Comprobación sintáctica C++20 de `apps/drhen_visualizer.cpp` con los headers SFML 3.1, Dear ImGui e ImGui-SFML incluidos: aprobada.
- `learning_tests` no terminó dentro del límite de ejecución disponible para esta comprobación; no se declara como suite aprobada en esta iteración.
- No se ejecutó una compilación MSVC ni la aplicación gráfica en Windows en este entorno.
