# DRHEN Resource Profiler v5 — Release notes

## Corrección principal

- Se detectó que v4 incluía el recorrido de telemetría neuronal del perfilador dentro del intervalo global de `Agent::act + Agent::reward`.
- v5 cronometra `Agent::act` y `Agent::reward` individualmente y calcula el total como la suma de ambos intervalos.
- El coste de `measure_activity()` se mide por separado como `profiler_activity_accounting`.
- Se mantienen la comparación emparejada por checkpoint, el estado/RNG coincidente y la alternancia del orden.
- El esquema JSON cambia a `drhen.resource_profile.v5`.

## Validación de desarrollo

- GCC, C++20: compilación headless del núcleo y ejecutables.
- `core_tests`, `env_tests`, `skill_world_tests`, `inference_tests`: 4/4 aprobadas.
- Smoke test con `model_a.bin`: informes CSV/JSON/Markdown generados y JSON parseado correctamente.
- `learning_tests`: no incluida en esta validación.
- Compilación gráfica MSVC/Windows: pendiente de validación en el equipo del usuario.

## Límites

El benchmark de Agent todavía utiliza estímulos y recompensas sintéticas, no episodios reales de SkillWorld/GridWorld. Los campos de `AgentConfig` que no están serializados se reconstruyen con valores predeterminados documentados. La inferencia es un paso congelado contrafactual por checkpoint, no throughput de despliegue sostenido.
