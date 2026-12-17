# DRHEN Resource Profiler v2

## Objetivo

La v2 conserva las mediciones de archivo, memoria de `Network`, Working Set y `Network::tick` de v1. Añade un benchmark real del contrato de `Agent` para separar el coste de inferencia del coste de aprendizaje.

## Uso

El benchmark de `Agent` es opcional. Sin `--agent-decisions`, se conserva el comportamiento de v1:

```powershell
.\build\Release\drhen_profile.exe .\reports\model_a.bin --ticks 20000 --out .\reports\profile_model_a
```

Para medir decisiones congeladas y entrenamiento:

```powershell
.\build\Release\drhen_profile.exe .\reports\model_a.bin --ticks 20000 --agent-decisions 1000 --out .\reports\profile_model_a_agent_1000
```

Genera los mismos tres archivos: `resource_profile.csv`, `resource_profile.json` y `resource_profile.md`. El esquema JSON es `drhen.resource_profile.v2`.

## Qué mide el benchmark de Agent

1. Carga el modelo y reconstruye el contrato de puertos del Skill Lab mediante `infer_skill_topology()`.
2. Conserva los `Params` de `Network` que están guardados en el cerebro.
3. Crea un `Agent` de inferencia, congela el aprendizaje y mide `Agent::act`.
4. Vuelve a cargar el archivo original para que el benchmark de inferencia no contamine el estado de entrenamiento.
5. Crea un segundo `Agent` con aprendizaje habilitado y mide por separado `Agent::act`, `Agent::reward` y el coste combinado.
6. Registra media, mediana, p95, p99, mínimo y máximo de latencia por decisión.
7. Registra distribución de acciones, cambios neuronales/sinápticos y Working Set después de ejecutar todos los benchmarks.

Cada modo realiza 100 decisiones de calentamiento que no entran en las estadísticas. El número medido se configura mediante `--agent-decisions N`.

## Configuración asumida y reproducibilidad

El formato DRHN guarda parámetros y estado de `Network`, pero no todos los campos de `AgentConfig`. Por ello la herramienta documenta explícitamente los supuestos:

- Parámetros neuronales y estructurales: se cargan del `.bin`.
- Topología de puertos: se infiere del contrato Skill Lab (8 entradas, 4 acciones, grupos de salida compatibles).
- `window_ticks`: 40 por defecto.
- `max_rate`: 0.25 por defecto.
- `baseline_rate`: 0.05 por defecto.
- Normalización de dopamina y crédito específico por acción: valores predeterminados de `AgentConfig`.
- Entradas: patrones sintéticos one-hot cíclicos; el RNG de spikes del agente sigue activo.
- Recompensa en entrenamiento: +1.0 cada cuarta decisión y -0.25 en las restantes.
- Semilla fija de benchmark: 20261110.

Estos valores no deben confundirse con la configuración histórica desconocida del entrenamiento que produjo el `.bin`. El informe los identifica como supuestos. Para comparación entre modelos deben conservarse iguales.

## Límites

- El benchmark de `Agent` usa observaciones sintéticas, no simula un episodio de `GridWorld` ni de `SkillWorld`.
- La inferencia mide `Agent::act` con plasticidad congelada.
- El entrenamiento mide `Agent::act` con plasticidad activa y `Agent::reward` por separado y combinado.
- El coste de un episodio completo, incluyendo ambiente, reset, movimiento y terminación, se añadirá en una fase posterior.
- La memoria interna continúa siendo una estimación por capacidad y no incluye overhead exacto del allocator ni fragmentación. El Working Set posterior a los benchmarks y el pico del proceso incluyen la ejecución de las pruebas de `Agent`, pero siguen representando al proceso completo, no solo al cerebro.
- Working Set es una métrica del proceso completo, no exclusivamente del cerebro.
- No se deben comparar tiempos entre equipos o configuraciones diferentes sin controlar CPU, compilador, versión, energía y carga del sistema.

La memoria interna estimada y el Working Set no se deben sumar: describen ámbitos distintos.
