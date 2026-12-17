# DRHEN Resource Profiler v1

## Alcance

`drhen_profile` perfila un cerebro `DRHN v6` guardado. Produce `resource_profile.csv`, `resource_profile.json` y `resource_profile.md`.

Incluye:

- Tamaño exacto del archivo en disco.
- Estimación de memoria reservada por capacidades de los contenedores de `Network`, separada en neuronas, sinapsis, adyacencia, historial estructural, auxiliares de plasticidad y parámetros/RNG.
- Working Set del proceso antes y después de cargar el cerebro, y Working Set máximo observado.
- Microbenchmark de `Network::tick` con plasticidad congelada y sin spikes externos.

## Uso

```powershell
cmake -S . -B build -A x64 -DDRHEN_BUILD_VISUALIZER=ON
cmake --build build --config Release --parallel
.\build\Release\drhen_profile.exe .\reports\model_a.bin --ticks 20000 --out .\reports\profile_model_a
```

El perfilador es una herramienta headless y puede compilarse aunque el visualizador esté desactivado.

## Interpretación y límites

- `model_file_bytes` es exacto para el archivo medido.
- `network_reserved_bytes_estimate` suma capacidades de contenedores y tamaños de payload conocidos. No incluye metadata exacta del allocator, fragmentación ni todos los costes de implementación de STL.
- `process_working_set_*` es una medición del sistema operativo del proceso completo, no exclusivamente del cerebro. Incluye runtime, ejecutable y dependencias.
- El microbenchmark actual mide ticks de la red, no decisiones completas de `Agent::act`. La latencia de decisión se añadirá en una fase posterior con observaciones y configuración de agente explícitas.
- El benchmark no debe compararse entre máquinas distintas sin controlar CPU, compilador, configuración y carga del sistema.

La memoria estimada interna y el Working Set son métricas distintas y no deben sumarse.
