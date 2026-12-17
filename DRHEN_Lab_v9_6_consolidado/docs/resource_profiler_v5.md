# DRHEN Resource Profiler v5

## Objetivo

La v5 corrige la contabilidad del tiempo combinado de entrenamiento detectada al revisar la implementación de v4. En v4, el cronómetro de `act + reward` comenzaba antes de `Agent::act` y terminaba después de `Agent::reward`, pero el recorrido `measure_activity()` del perfilador se ejecutaba entre ambos. Por tanto, el total publicado incluía trabajo de telemetría que no pertenecía al agente.

## Método de medición

- `Agent::act` en inferencia se cronometra por separado con el aprendizaje congelado.
- `Agent::act` con plasticidad se cronometra por separado.
- `Agent::reward` se cronometra por separado.
- La telemetría de actividad neuronal/sináptica (`measure_activity`) tiene su propio intervalo `profiler_activity_accounting`.
- El coste total de entrenamiento se calcula como la suma de los intervalos medidos de `Agent::act` y `Agent::reward`, excluyendo explícitamente la telemetría del perfilador.
- Se mantienen las copias emparejadas desde el mismo checkpoint canónico, con pesos, estados neuronales, trazas y RNG iguales antes de cada pareja.
- Las copias/restauraciones ocurren fuera de los intervalos cronometrados. La inferencia sigue siendo una medición contrafactual congelada de un paso por checkpoint, no una trayectoria congelada persistente.
- Se alterna el orden de medición entre inferencia y entrenamiento.

## Informes

Cada ejecución genera:

- `resource_profile.csv`
- `resource_profile.json` con esquema `drhen.resource_profile.v5`
- `resource_profile.md`

El informe separa media, mediana, p95, p99, mínimo y máximo de inferencia, entrenamiento, recompensa, telemetría y coste combinado. Conserva además los contadores de spikes, visitas estimadas a sinapsis, recorridos de trazas STDP y cambios estructurales.

## Límites experimentales

- El benchmark de `Agent` usa observaciones one-hot cíclicas y recompensas sintéticas; no simula episodios de GridWorld/SkillWorld, movimiento, colisiones ni terminación de tarea.
- Los parámetros de `Network` se cargan del `.bin`, la topología de puertos se infiere mediante el contrato de Skill Lab y los campos de `AgentConfig` no serializados usan valores predeterminados documentados.
- La comparación emparejada mide el coste marginal de `act` y `reward`, no el coste de copiar/checkpointar un agente.
- La inferencia emparejada es contrafactual de un paso. Para estimar throughput de despliegue se necesita además una trayectoria congelada persistente.
- Las visitas sinápticas y STDP son contadores derivados de spikes y conectividad, no contadores de instrucciones de CPU.
- La memoria de `Network` se estima por capacidad de contenedores; el Working Set es del proceso completo.

## Uso en Windows PowerShell

```powershell
cmake -S . -B build -A x64 -DDRHEN_BUILD_VISUALIZER=ON
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure -E learning_tests

# Network y Agent
.\build\Release\drhen_profile.exe .\reports\model_a.bin --ticks 20000 --agent-decisions 1000 --out .\reports\profile_model_a_agent_v5
```

No sobrescribir informes de versiones anteriores; cada ejecución debe utilizar una carpeta de salida nueva.
