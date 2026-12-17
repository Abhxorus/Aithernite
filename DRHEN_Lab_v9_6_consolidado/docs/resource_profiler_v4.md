# DRHEN Resource Profiler v4

## Objetivo

La v4 corrige una limitación metodológica detectada en v3: dos agentes que reciben un calentamiento común y después siguen trayectorias independientes dejan de representar el mismo estado durante las mediciones. A partir de ahí, la diferencia de latencia mezcla el coste de plasticidad con diferencias acumuladas en pesos, umbrales, potenciales, trazas, actividad y RNG.

## Método emparejado por decisión

1. Se carga el modelo y se infiere la topología compatible con Skill Lab.
2. Una trayectoria canónica recibe 100 decisiones sintéticas con plasticidad activa y recompensas.
3. Antes de cada decisión medida, el estado canónico se copia en dos agentes independientes.
4. La copia de inferencia se congela; la copia de entrenamiento mantiene plasticidad.
5. Ambas copias reciben la misma observación y parten de los mismos pesos, estados neuronales, trazas, elegibilidad y estado de RNG.
6. Se alterna el orden de ejecución por decisión.
7. Se cronometra `Agent::act`; en entrenamiento también se cronometra `Agent::reward` y su suma.
8. La trayectoria canónica avanza únicamente con la copia de entrenamiento. El siguiente par vuelve a partir de ese nuevo checkpoint.

La copia/restauración de agentes sucede fuera de los intervalos cronometrados y no forma parte de la latencia publicada. Por tanto, el benchmark mide el coste marginal de una decisión y una recompensa, no el coste de clonar/checkpointar un agente.

## Interpretación de inferencia

La métrica de inferencia v4 es una medición contrafactual de un paso congelado desde el mismo checkpoint que la medición de entrenamiento de esa decisión. No es una trayectoria completa de 1.000 decisiones en modo congelado. Esta elección permite aislar el coste de la plasticidad desde estados emparejados. Para medir throughput de despliegue de una red ya entrenada deberá añadirse una prueba distinta de trayectoria de inferencia persistente sobre un checkpoint final.

## Actividad neuronal y sináptica

Se registran deltas de `spike_totals` por capa y rol en cada rama, después de `Agent::act` y fuera del intervalo cronometrado. Las visitas de entrega se derivan de spikes presinápticos y grado de salida de la topología correspondiente a esa decisión. Los recorridos de trazas STDP se derivan de las sinapsis plásticas entrantes y salientes.

Estos contadores explican el trabajo de red aproximado, pero no equivalen a instrucciones de CPU ni a contadores hardware. La contabilidad STDP incluye recorridos relevantes, no cambios efectivos de peso. Si se permite crecimiento o poda entre decisiones, cada muestra utiliza su propia topología; el indicador `topology_unchanged` avisa si la estructura total cambió durante la ventana.

## Configuración y límites

- Los parámetros de `Network` se cargan del `.bin`.
- La topología de puertos se infiere mediante el contrato de Skill Lab.
- Los campos de `AgentConfig` que no están serializados siguen usando valores predeterminados y se documentan en el informe.
- Las observaciones son patrones sintéticos one-hot cíclicos; el RNG de codificación sensorial permanece activo.
- La recompensa sintética es +1.0 cada cuarta decisión y -0.25 en las restantes.
- No se simula un episodio completo de GridWorld/SkillWorld, movimiento, colisiones ni cierre de episodios.
- El Working Set mide el proceso completo. La memoria interna de Network es una estimación por capacidad; no deben sumarse como si fueran la misma categoría.
- No comparar tiempos absolutos entre máquinas distintas sin controlar CPU, compilador, energía y carga del sistema.

## Uso

```powershell
cmake -S . -B build -A x64 -DDRHEN_BUILD_VISUALIZER=ON
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure -E learning_tests

.\build\Release\drhen_profile.exe .\reports\model_a.bin --ticks 20000 --agent-decisions 1000 --out .\reports\profile_model_a_agent_v4
```

Se generan `resource_profile.csv`, `resource_profile.json` y `resource_profile.md`. El esquema JSON es `drhen.resource_profile.v4`.
