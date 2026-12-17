# DRHEN v6 Evolutivo — referencia técnica

## Organización

- `include/drhen/neuron_types.hpp` / `src/neuron_types.cpp`: registro de tipos y callbacks de dinámica LIF/ALIF.
- `include/drhen/network.hpp` / `src/network.cpp`: estado neuronal, UID, grafo sináptico, telemetría G, estructura dinámica y DRHN v6.
- `include/drhen/experiment.hpp` / `src/experiment.cpp`: experimento reproducible A/B/C/D, informes y evaluación de retención.
- `src/agent.cpp`: crédito de acciones redimensionado para poblaciones ocultas dinámicas.
- `apps/drhen_train.cpp` y `apps/drhen_lab.cpp`: modo CLI `--abcd`.
- `apps/drhen_visualizer.cpp`: panel de regulación evolutiva y datos de neuronas LIF/ALIF.

## Tipos neuronales

`NeuronTypeRegistry` asigna IDs persistentes: `1 = LIF`, `2 = ALIF`, y expone `register_type`
para registrar nuevos descriptores antes de crear/cargar sus redes. El registro es concurrente
para lecturas y los descriptores no se eliminan durante la ejecución, por lo que sus punteros
siguen siendo válidos durante inferencia. La red almacena un ID y `NeuronTypeParameters` por
neurona. Cada descriptor define un callback de integración, otro de respuesta al spike y
parámetros predeterminados. ALIF conserva una variable de adaptación y añade `beta` tras disparar;
la adaptación decae con `tau_adaptation` y se suma al umbral. `TopologySpec` permite configurar
por separado el tipo y los parámetros de la población oculta excitatoria y de las salidas; el
valor predeterminado es LIF para conservar los experimentos de referencia.

## Evaluador estructural

Al cerrar un episodio, los agentes deben llamar `Network::record_episode_result(success)`.
El evaluador usa una ventana deslizante `evaluation_window` y calcula:

- `E`: proporción de episodios fallidos en la ventana.
- `S`: fracción de neuronas homeostáticas cercanas a umbrales/potenciales límite.
- `C`: fracción de ticks observados con múltiples neuronas disparando.
- `P`: indicador de estancamiento si la tasa de éxito de la ventana varía menos de 2 puntos porcentuales respecto a la anterior.

El crecimiento se habilita tras `required_consecutive` evaluaciones consecutivas por encima de
`g_threshold`, si la magnitud acumulada de cambio plástico es baja o el rendimiento continúa
estancado con error persistente (`E >= 0.20`). Es una heurística operacional y debe calibrarse
con múltiples semillas y tareas; no equivale a una prueba formal de imposibilidad de aprendizaje.

## Políticas

Los bits `PruneSynapses`, `GrowSynapses`, `Neurogenesis` y `PruneNeurons` permiten combinar
operaciones. `StructuralFull` activa los cuatro. `Params::structural` se conserva para compatibilidad v5: los archivos v5 que lo tenían
activado continúan usando el adaptador estructural heredado al migrarse. Al seleccionar una
política v6 de forma explícita, el laboratorio desactiva ese interruptor antiguo para evitar
que se mezclen motores estructurales en un grupo experimental.

La sinaptogénesis usa pares dirigidos Input/Excitatory -> Excitatory con coactivación en el mismo
tick y puntuación acumulada con decaimiento. La neurogénesis genera únicamente neuronas ocultas
excitatorias ALIF y selecciona enlaces de coactividad; no crea inhibidoras. Los límites principales
son `max_synapses_total`, `max_incoming`, `max_outgoing`, `max_neurons_total` (slots asignados, incluidos los IDs históricos inactivos), y los presupuestos
por evento. La poda sináptica conserva fan-in mínimo y al menos una salida por presináptica;
la poda neuronal verifica ambos invariantes antes de desconectar sus aristas.

La poda de sinapsis requiere peso débil persistente, ausencia de consolidación y contribución
funcional inactiva. Se respeta el fan-in mínimo y se evita eliminar la última salida de un nodo.
La poda neuronal solo retira excitatorias ocultas que superan edad/inactividad mínimas y no tienen
sinapsis de atajo I/O protegidas.

## DRHN v6 y migración v5

El encabezado conserva `DRHN` y el `uint32` siguiente identifica la versión. El payload v6 conserva
el bloque `Params` histórico y agrega `EvolutionConfig`, arreglos neuronales nuevos, metadatos de
sinapsis, UID, contadores, métricas G, ventana de resultados, coactivaciones e historial estructural.
El payload actual escribe estructuras POD del compilador anfitrión; por tanto, v6 es compatible
con la misma ABI/arquitectura de compilación, pero todavía no define un formato canónico endian-neutral
ni serialización campo-a-campo para intercambiar archivos entre ABIs distintas.

Al cargar v5 se leen los campos en el orden exacto de la serialización histórica. Todas las unidades
se asignan a LIF, UID se determina por índice + 1, adaptación y edad inician en cero y se conservan
pesos, trazas, roles, capas, RNG y conectividad. El siguiente `save()` escribe v6.

## Experimento A/B/C/D

A/B/C/D parte de cuatro copias de una misma red, entornos con semillas emparejadas por tarea y RNG
propios. `episodes_X.csv` almacena éxito, peligros, timeout, recompensa, tamaño de grafo y G. `retention.csv`
registra evaluación congelada por tarea. `comparison.csv` incluye velocidad de aprendizaje, tasas de
éxito, eventos estructurales, coste temporal y memoria estimada. El tamaño exacto del archivo se
registra en `summary.md`.

Ejemplo:

```bash
./build/drhen_lab --abcd reports/v6_abcd --abcd-episodes 500 --retention-episodes 100 --seeds 1
```
