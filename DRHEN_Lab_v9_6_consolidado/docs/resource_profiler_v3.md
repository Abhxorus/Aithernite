# DRHEN Resource Profiler v3

## Objetivo

La v3 corrige dos limitaciones metodológicas del benchmark de `Agent` de v2 y añade contadores de actividad para explicar por qué dos modos pueden tener latencias diferentes.

## Cambios metodológicos

1. **Calentamiento emparejado:** se crean dos agentes desde copias del mismo `.bin` y con la misma semilla. Ambos reciben las mismas 100 decisiones y recompensas con aprendizaje activo. Una vez terminado el calentamiento, se congela únicamente el agente de inferencia.
2. **Orden alternado:** durante la ventana medida, inferencia y entrenamiento alternan qué modo se ejecuta primero en cada decisión. Esto reduce el sesgo sistemático de ejecutar siempre un modo antes que el otro.
3. **Actividad neuronal:** se registran los deltas de `spike_totals`, separados por capa y rol.
4. **Trabajo sináptico derivado:** se estiman las visitas de propagación multiplicando spikes presinápticos por grado de salida. También se cuentan los recorridos de sinapsis plásticas entrantes y salientes que corresponden a actualizaciones de trazas STDP.
5. **Coherencia estructural:** el informe indica si la topología se mantuvo estable. Los conteos de visitas sinápticas son exactos cuando no hubo altas ni bajas de neuronas o sinapsis durante la ventana medida.

## Uso

```powershell
cmake -S . -B build -A x64 -DDRHEN_BUILD_VISUALIZER=ON
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure -E learning_tests

.\build\Release\drhen_profile.exe .\reports\model_a.bin --ticks 20000 --agent-decisions 1000 --out .\reports\profile_model_a_agent_v3
```

Se generan `resource_profile.csv`, `resource_profile.json` y `resource_profile.md`. El esquema JSON es `drhen.resource_profile.v3`.

## Actividad registrada

Por cada modo se informa:

- Spikes totales y por decisión.
- Spikes de entrada, neuronas ocultas excitatorias, ocultas inhibitorias y salida.
- Visitas a sinapsis de propagación, totales y por decisión.
- Recorridos de trazas STDP, totales y por decisión.
- Indicador de topología sin cambios.

Las visitas a sinapsis se derivan de los contadores de spikes y la adyacencia actual. Si cambia la topología durante el intervalo medido, el informe marca `topology_unchanged=false`; en ese caso los recorridos calculados con el grado final deben tratarse como aproximaciones, no como contadores exactos históricos.

Las actualizaciones de trazas STDP se estiman a partir de las sinapsis plásticas entrantes y salientes de cada neurona que disparó. Este contador describe los recorridos relevantes para STDP, no el número de modificaciones efectivas de pesos ni el trabajo de coactivación.

## Configuración y límites

- Los parámetros de `Network` se cargan del `.bin`.
- La topología de puertos se infiere mediante el contrato de Skill Lab.
- Los campos de `AgentConfig` no serializados continúan usando sus valores predeterminados, documentados en el informe.
- Las observaciones son patrones sintéticos one-hot cíclicos; el RNG de codificación de spikes permanece activo.
- La recompensa sintética es +1.0 cada cuarta decisión y -0.25 en las restantes.
- El benchmark no simula `GridWorld`/`SkillWorld`, movimiento, colisiones ni cierre de episodios.
- El tiempo de inferencia y entrenamiento incluye el coste del perfilador de latencia, pero los contadores de actividad se derivan fuera de la ventana cronometrada para no añadir recorridos de inspección al tiempo medido.
- El Working Set representa el proceso completo. La memoria interna de `Network` sigue siendo una estimación por capacidad; ambas métricas describen ámbitos diferentes y no deben sumarse.
- No se deben comparar tiempos entre equipos diferentes sin controlar procesador, compilador, configuración de energía, versión del binario y carga del sistema.
