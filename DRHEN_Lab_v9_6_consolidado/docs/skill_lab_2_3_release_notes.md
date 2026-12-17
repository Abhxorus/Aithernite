# DRHEN Skill Lab 2.3

## Objetivo
Preparar el laboratorio para experimentos reproducibles y para evaluar futuras arquitecturas neuronales sin mezclar cambios de interfaz con cambios del núcleo.

## Cambios

- **Informes persistentes por sesión** en `reports/experiment_YYYYMMDD_HHMMSS/`.
- `episodes.csv`: un registro por episodio con semilla, tarea, resultado, pasos, recompensa, spikes acumulados de capas ocultas/salida, sinapsis vivas, peso medio, saturación, tasa oculta estimada y contadores de crecimiento/poda.
- `spikes.csv`: evento por spike con tick global de decisión, id neuronal, rol y capa.
- `experiment_manifest.json`: manifiesto con semilla, configuración del agente, entorno y parámetros principales de la red.
- `summary.md`: resumen acumulado, actualizado después de cada episodio. Si el programa se cierra durante el entrenamiento, conserva el último resumen escrito y los CSV ya volcados.
- **Comparador A/B** exporta un CSV y Markdown con porcentaje de éxito por tarea, diferencia en puntos porcentuales, rutas de los modelos y cantidad de episodios.
- **Monitor temporal de spikes**: raster reciente de actividad neuronal para observar sincronía, neuronas silenciosas y actividad persistente.
- **Editor de condiciones del sandbox**: pasos máximos, frecuencia de movimiento del peligro, coste por paso, recompensa de objetivo, penalización del peligro y shaping. Los cambios se aplican al reiniciar el episodio.

## Estructura de informes

```text
reports/
  experiment_YYYYMMDD_HHMMSS/
    experiment_manifest.json
    episodes.csv
    spikes.csv
    summary.md
  comparison_YYYYMMDD_HHMMSS.csv
  comparison_YYYYMMDD_HHMMSS.md
```

## Limitaciones conocidas y decisiones de compatibilidad

- El comparador sigue leyendo cerebros `DRHN v5` con contrato de 8 entradas y 4 acciones. No interpreta formatos futuros ni presume compatibilidad con ALIF u otros modelos neuronales.
- El manifiesto guarda configuración del agente, entorno y parámetros principales de LIF/STDP/homeostasis, pero la serialización binaria del cerebro sigue siendo `DRHN v5`; no se debe confundir un snapshot de `Network` con un checkpoint completo del agente.
- El editor de esta versión modifica condiciones/recompensas del entorno, no dibuja paredes arbitrarias. Las observaciones actuales codifican dirección al objetivo y al peligro, pero no ocupación de celdas ni colisiones con paredes. Añadir paredes sin ampliar y versionar el contrato sensorial produciría tareas parcialmente imposibles y comparaciones engañosas. La edición geométrica se reserva para una iteración con sensores explícitos de obstáculos y escenarios versionados.
- El raster visual conserva 180 decisiones recientes en memoria; `spikes.csv` conserva el historial completo de spikes de la sesión en disco.

## Validación

- Core y herramientas headless compilados con C++20.
- `core_tests`, `env_tests`, `skill_world_tests`, `inference_tests`: 4/4 aprobados.
- `apps/drhen_visualizer.cpp`: comprobación sintáctica C++20 con cabeceras SFML 3.1 / ImGui.
- No se realizó una compilación gráfica MSVC/Windows en este entorno. La validación final del ejecutable debe hacerse en Windows 11 con Visual Studio 2022.
