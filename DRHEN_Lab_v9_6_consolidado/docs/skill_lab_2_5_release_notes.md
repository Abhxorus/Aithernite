# D.R.H.E.N. Skill Lab 2.5

## Novedades

- Nuevo panel **Explorador de cerebros | neuronas y conexiones**.
- Selector de fuente: cerebro activo, modelo A o modelo B.
- Inspección por identificador de neurona: rol, capa, potencial, umbral adaptativo, frecuencia estimada y spikes acumulados.
- Listado de hasta 10 conexiones entrantes y 10 salientes, con peso, tipo excitatorio/inhibitorio y estado plástico/fijo.
- Los informes de comparación A/B ahora se guardan en una carpeta propia con CSV, resumen Markdown y manifiesto JSON.
- Documentación explícita de la limitación actual: A/B se evalúan congelados; el entrenamiento de la interfaz sigue limitado al cerebro activo.

## Compatibilidad experimental

No se modificó la dinámica de la red, la política de aprendizaje, el contrato de SkillWorld ni la plasticidad estructural. Los modelos A/B siguen siendo instantáneas cargadas desde archivos y la comparación no altera sus pesos.

## Verificación

- Compilación Release del núcleo y aplicaciones de consola en Linux: correcta.
- 4 suites rápidas: aprobadas (core, entorno, SkillWorld e inferencia).
- `learning_tests` no se incluyó en esta pasada por su duración estadística.
- El visualizador SFML/ImGui requiere compilación y prueba gráfica en Windows 11/MSVC; no se declara validado gráficamente en este entorno Linux.

## Skill Lab 2.6 — entrenamiento paralelo A/B

- Se añade el panel **Entrenamiento paralelo A/B**.
- A y B entrenan con instancias independientes de `Agent`, `Network`, `SkillWorld` y RNG neuronal.
- Ambos mundos usan la misma semilla base y secuencia de generación para que los episodios sean comparables; las semillas internas de los agentes son distintas.
- Se puede iniciar A, B o ambos, pausar/reanudar cada uno y fijar episodios por cerebro.
- Al completar el límite, cada red entrenada se guarda en el archivo `.bin` que tenía cargado su slot.
- Cada entrenamiento crea `reports/parallel_.../episodes.csv` y `summary.md`.
- La evaluación comparativa congelada A/B sigue separada: después del entrenamiento se puede pulsar **Comparar A vs B** para medir los modelos ya actualizados en las cuatro tareas.
- Se impide iniciar el segundo slot si A y B apuntan al mismo archivo, para evitar sobrescrituras cruzadas.

Límite actual: el entrenamiento paralelo de esta fase trabaja sobre la tarea seleccionada al iniciar cada slot; todavía no ejecuta un currículo independiente por modelo. Los informes paralelos son independientes de los informes del cerebro principal.
