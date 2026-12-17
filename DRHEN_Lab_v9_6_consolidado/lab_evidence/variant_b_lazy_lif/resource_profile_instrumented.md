# DRHEN Resource Profile v5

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
| Working Set antes/después de carga | 1826816 / 2498560 | Sistema operativo |
| Working Set después de benchmarks | 3620864 | Sistema operativo |
| Working Set máximo | 4689920 | Sistema operativo |

## Microbenchmark de Network

- Ticks: 50000
- Tiempo: 0.261355 s
- Tiempo medio por tick: 5227.1 ns

**Alcance:** mide `Network::tick` sin spikes externos. No equivale a latencia de decisión de `Agent::act`.

## Instrumentación interna de tick

Esta sección procede de una segunda ejecución instrumentada y no debe compararse como benchmark de rendimiento.

| Métrica | Valor |
|---|---:|
| Ticks instrumentados | 50000 |
| Slots de trazas recorridos | 9100000 |
| Slots neuronales recorridos | 9100000 |
| Integraciones neuronales | 8700000 |
| Spikes procesados | 1443 |
| Visitas sinápticas salientes | 1443 |
| Visitas sinápticas entrantes | 0 |
| Decaimiento de trazas | 3232854 ns |
| Integración | 268333046 ns |
| Propagación y plasticidad | 1558303 ns |

## Benchmark de Agent

- Decisiones medidas: 20 por modo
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
- El tiempo combinado es la suma de los intervalos cronometrados de `act` y `reward`; excluye el recorrido de telemetría del perfilador.

| Etapa | Media (µs) | Mediana (µs) | p95 (µs) | p99 (µs) |
|---|---:|---:|---:|---:|
| Inferencia: Agent::act con aprendizaje congelado | 147.153 | 132.508 | 210.876 | 266.831 |
| Entrenamiento: Agent::act con plasticidad | 149.259 | 136.665 | 193.591 | 228.373 |
| Actualización: Agent::reward | 50.2753 | 40.3 | 101.332 | 159.649 |
| Telemetría del perfilador (fuera del coste del agente) | 1.88885 | 1.362 | 4.197 | 5.438 |
| Entrenamiento total: act + reward (sin telemetría) | 199.534 | 179.52 | 272.379 | 300.811 |

- Neuronas activas al inicio/final: 182 / 182
- Neuronas nacidas/podadas durante la medición: 0 / 0
- Sinapsis al inicio de medición de entrenamiento: 4710
- Sinapsis al final: 4710
- Sinapsis creadas durante la medición: 0
- Sinapsis podadas durante la medición: 0
- Distribución de acciones (inferencia): [6, 5, 4, 5]
- Distribución de acciones (entrenamiento): [5, 3, 7, 5]

### Actividad durante las decisiones

| Métrica | Inferencia | Entrenamiento |
|---|---:|---:|
| Spikes por decisión | 28.3 | 28.15 |
| Spikes totales | 566 | 563 |
| Spikes de entrada | 187 | 187 |
| Spikes ocultas excitatorias | 241 | 238 |
| Spikes ocultas inhibitorias | 60 | 61 |
| Spikes de salida | 78 | 77 |
| Visitas a sinapsis por decisión | 773.65 | 770.5 |
| Visitas estimadas a trazas STDP por decisión | 0 | 860.7 |

**Nota:** las visitas a sinapsis se derivan de los spikes y el grado de salida actual. Son exactas si la topología no cambia durante la ventana medida. Las actualizaciones STDP contabilizan los recorridos de sinapsis plásticas entrantes y salientes.

**Interpretación:** el benchmark separa coste de decisión, actualización de recompensa, coste combinado del agente y coste de telemetría. El coste combinado excluye el trabajo de inspección del perfilador. No simula movimiento, colisiones ni cierre de episodios de GridWorld.

## Limitaciones de memoria

La memoria interna es una estimación basada en capacidades de contenedores. No incluye metadata del asignador ni fragmentación. El Working Set incluye el ejecutable, runtime y dependencias cargadas.
