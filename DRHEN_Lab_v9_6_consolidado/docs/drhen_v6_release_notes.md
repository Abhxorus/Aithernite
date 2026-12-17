# DRHEN v6 Evolutivo — notas de integración

## Entregables

- `neuron_types.hpp/.cpp`: registro de tipos LIF/ALIF y registro extensible para tipos personalizados.
- `topology.hpp/.cpp`: selección del tipo neuronal y parámetros por población oculta excitatoria y salida.
- `network.hpp/.cpp`: UIDs estables, slots históricos, estado ALIF, telemetría G, coactivación, sinaptogénesis,
  neurogénesis excitatoria, poda y serialización DRHN v6.
- `experiment.hpp/.cpp`: cuatro grupos A/B/C/D, evaluación congelada de retención e informes CSV/Markdown/JSON.
- `drhen_train` y `drhen_lab`: opciones `--abcd` y `--abcd-episodes`.
- `drhen_visualizer.cpp`: panel de regulación evolutiva y visualización de la población creada dinámicamente.

## Experimento A/B/C/D

A = STDP + dopamina y topología fija; B = poda de sinapsis y neuronas; C = sinaptogénesis y neurogénesis;
D = crecimiento y poda combinados. Los grupos copian la misma instantánea inicial, recorren las tareas
con semillas emparejadas de mundo y mantienen RNG/estados neuronales independientes. El ejecutor avanza
los cuatro grupos en lockstep para mantener determinismo; no crea cuatro hilos de sistema operativo.

Ejemplo:

```bash
./build/drhen_lab --abcd reports/abcd --abcd-episodes 500 --retention-episodes 100 --seed-start 1
./build/drhen_train --abcd reports/abcd_train --abcd-episodes 500 --retention-episodes 100 --seed 1
```

Cada ejecución escribe `episodes_A.csv` ... `episodes_D.csv`, `comparison.csv`, `retention.csv`,
`experiment_manifest.json`, `summary.md` y `model_A.bin` ... `model_D.bin`. La retención se mide con
aprendizaje congelado. `comparison.csv` incluye porcentaje de éxito, fallos, episodios hasta una ventana
móvil del 80%, nacimientos/muertes, sinapsis creadas/podadas, tiempo y memoria estimada.

## Detalles y límites conocidos

- La creación estructural ocurre en las fronteras de modulación dopaminérgica y respeta un intervalo
  configurable de ticks (32 por defecto), para evitar un recorrido completo del grafo por cada recompensa.
- El crecimiento está condicionado por G, ventanas consecutivas y estancamiento de STDP salvo que
  `require_gating` se desactive explícitamente para pruebas controladas.
- La neurogénesis crea exclusivamente ALIF ocultas excitatorias. No se crean neuronas inhibitorias.
- Los IDs nunca se reutilizan; `max_neurons_total` limita los slots asignados, incluso los slots históricos
  inactivos. Las podas preservan fan-in, salida mínima, puertos y atajos directos Input→Output.
- El migrador abre archivos DRHN v5 y los convierte a v6 al guardarlos. En v5 las unidades se migran a LIF.
- El payload v6 actual usa estructuras POD del compilador anfitrión. Por ahora no es un contenedor
  endian-neutral ni una ABI universal: para intercambiar archivos entre toolchains/plataformas diferentes
  se recomienda una futura serialización campo-a-campo.
- C y S en G son aproximaciones operativas (co-disparo temporal y saturación); no representan por sí solas
  semántica ni especialización neuronal.
- La memoria estimada del CSV es aproximada; los bytes del archivo `.bin` sí se miden directamente.

## Validación en este entorno

- Compilación Release del núcleo y aplicaciones de consola: correcta.
- 41/41 pruebas de `core_tests`: correctas.
- `core_tests`, `env_tests`, `skill_world_tests`, `inference_tests`: 4/4 suites rápidas pasan.
- Migración desde los modelos DRHN v5 de ejemplo y reapertura del archivo convertido a v6: correcta.
- Smoke test de las cuatro variantes: produjo los cuatro modelos v6, CSV por grupo, manifiesto, comparación,
  retención y resumen.
- `apps/drhen_visualizer.cpp`: compilación sintáctica C++20 (`-fsyntax-only`) con cabeceras SFML/ImGui: correcta.
- `learning_tests`, suite estadística de larga duración: no se certifica en esta pasada; una ejecución previa
  superó el límite de 200 segundos del entorno.
- La aplicación gráfica no se ha enlazado ni ejecutado en Windows 11/MSVC desde este entorno Linux.

## Actualización v6.1 — Growth Lab y visualización

- Nuevo cerebro: edición de la cantidad inicial de neuronas E/I, semilla nueva y número de generación visible.
- Clic directo en el mapa neuronal para seleccionar y resaltar neuronas en el explorador.
- Panel evolutivo con activación exploratoria de crecimiento que omite G, con presupuestos explícitos y límites prácticos.
- Informes del visualizador ampliados con `structural_events.csv`, contadores por episodio, G/E/S/C/P y manifiesto topológico.
- A/B/C/D admite `--growth-exploratory` y escribe un CSV de eventos estructurales independiente por grupo.
- Se incluye `reports/growth_exploratory_smoke/` como evidencia de un ensayo de 80 episodios por tarea y grupo con crecimiento real observado.
