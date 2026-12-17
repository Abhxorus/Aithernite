# DRHEN Resource Profile v4

- Modelo: `model_a.bin`
- Neuronas activas: 182
- Sinapsis activas: 4710

| Recurso | Bytes | Tipo de medición |
|---|---:|---|
| Archivo cerebral | 152406 | Exacto |
| Network reservado | 604862 | Estimación por capacidad |
| Neuronas | 16198 | Estimación por capacidad |
| Sinapsis | 524288 | Estimación por capacidad |
| Adyacencia | 62448 | Estimación por capacidad |
| Historial estructural | 0 | Estimación por capacidad |
| Auxiliares de plasticidad | 1624 | Estimación por capacidad |
| Working Set antes/después de carga | 1822720 / 2490368 | Sistema operativo |
| Working Set después de benchmarks | 3645440 | Sistema operativo |
| Working Set máximo | 5070848 | Sistema operativo |

## Microbenchmark de Network

- Ticks: 20000
- Tiempo: 0.100615 s
- Tiempo medio por tick: 5030.74 ns

**Alcance:** mide `Network::tick` sin spikes externos. No equivale a latencia de decisión de `Agent::act`.

## Benchmark de Agent

- Decisiones medidas: 1000 por modo
- Calentamiento: 100 decisiones con plasticidad activa en una trayectoria canónica (fuera del tiempo medido)
- Ventana: 40 ticks/decisión
- Entradas/salidas: 8 / 4 acciones, grupos de 5 neuronas
- `max_rate`: 0.25; `baseline_rate`: 0.05
- Dopamina normalizada: sí; crédito específico por acción: sí
- Política de evolución (bitmask): 0
- Plasticidad estructural habilitada en el modelo: no
- Configuración: parámetros `Network` cargados del `.bin`; puertos inferidos; campos de `AgentConfig` no serializados usan valores predeterminados.
- Estímulos: patrones one-hot cíclicos sintéticos; el RNG de codificación sensorial sigue activo.
- Recompensa de entrenamiento: +1.0 cada cuarta decisión y -0.25 en las demás.

- Comparación emparejada: antes de cada decisión medida se clonan dos agentes desde el mismo estado canónico; uno se congela y el otro aprende.
- Las copias/restauraciones quedan fuera de los intervalos cronometrados. La inferencia es una medición contrafactual de un paso en cada checkpoint de la trayectoria de aprendizaje, no una trayectoria congelada persistente.
- Orden de medición: inferencia y entrenamiento alternan qué modo se ejecuta primero en cada decisión.

| Etapa | Media (µs) | Mediana (µs) | p95 (µs) | p99 (µs) |
|---|---:|---:|---:|---:|
| Inferencia: Agent::act con aprendizaje congelado | 134.589 | 126.82 | 176.195 | 284.937 |
| Entrenamiento: Agent::act con plasticidad | 160.486 | 148.493 | 245.649 | 336.935 |
| Actualización: Agent::reward | 41.1147 | 39.389 | 52.349 | 92.83 |
| Entrenamiento total: act + reward | 204.362 | 192.159 | 301.443 | 389.625 |

- Neuronas activas al inicio/final: 182 / 182
- Neuronas nacidas/podadas durante la medición: 0 / 0
- Sinapsis al inicio de medición de entrenamiento: 4710
- Sinapsis al final: 4710
- Sinapsis creadas durante la medición: 0
- Sinapsis podadas durante la medición: 0
- Distribución de acciones (inferencia): [238, 237, 269, 256]
- Distribución de acciones (entrenamiento): [242, 226, 271, 261]

### Actividad durante las decisiones

| Métrica | Inferencia | Entrenamiento |
|---|---:|---:|
| Spikes por decisión | 43.289 | 42.923 |
| Spikes totales | 43289 | 42923 |
| Spikes de entrada | 9908 | 9908 |
| Spikes ocultas excitatorias | 19769 | 19557 |
| Spikes ocultas inhibitorias | 9531 | 9386 |
| Spikes de salida | 4081 | 4072 |
| Visitas a sinapsis por decisión | 1253.81 | 1243.23 |
| Actualizaciones de trazas STDP por decisión | 0 | 1153.93 |

**Nota:** las visitas a sinapsis se derivan de los spikes y el grado de salida actual. Son exactas si la topología no cambia durante la ventana medida. Las actualizaciones STDP contabilizan los recorridos de sinapsis plásticas entrantes y salientes.

**Interpretación:** el benchmark separa coste de decisión, actualización de recompensa y coste combinado. No simula movimiento, colisiones ni cierre de episodios de GridWorld.

## Limitaciones de memoria

La memoria interna es una estimación basada en capacidades de contenedores. No incluye metadata del asignador ni fragmentación. El Working Set incluye el ejecutable, runtime y dependencias cargadas.
