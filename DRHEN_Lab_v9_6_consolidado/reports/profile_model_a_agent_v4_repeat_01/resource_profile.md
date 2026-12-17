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
| Working Set antes/después de carga | 1826816 / 2494464 | Sistema operativo |
| Working Set después de benchmarks | 3633152 | Sistema operativo |
| Working Set máximo | 5070848 | Sistema operativo |

## Microbenchmark de Network

- Ticks: 20000
- Tiempo: 0.102724 s
- Tiempo medio por tick: 5136.19 ns

**Alcance:** mide `Network::tick` sin spikes externos. No equivale a latencia de decisión de `Agent::act`.

## Benchmark de Agent

- Decisiones medidas: 500 por modo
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
| Inferencia: Agent::act con aprendizaje congelado | 136.895 | 118.068 | 161.482 | 379.739 |
| Entrenamiento: Agent::act con plasticidad | 162.808 | 146.249 | 212.599 | 370.285 |
| Actualización: Agent::reward | 47.9211 | 40.561 | 50.456 | 108.754 |
| Entrenamiento total: act + reward | 213.474 | 190.586 | 285.619 | 478.388 |

- Neuronas activas al inicio/final: 182 / 182
- Neuronas nacidas/podadas durante la medición: 0 / 0
- Sinapsis al inicio de medición de entrenamiento: 4710
- Sinapsis al final: 4710
- Sinapsis creadas durante la medición: 0
- Sinapsis podadas durante la medición: 0
- Distribución de acciones (inferencia): [121, 115, 139, 125]
- Distribución de acciones (entrenamiento): [120, 105, 142, 133]

### Actividad durante las decisiones

| Métrica | Inferencia | Entrenamiento |
|---|---:|---:|
| Spikes por decisión | 43.116 | 42.62 |
| Spikes totales | 21558 | 21310 |
| Spikes de entrada | 4929 | 4929 |
| Spikes ocultas excitatorias | 9865 | 9722 |
| Spikes ocultas inhibitorias | 4681 | 4582 |
| Spikes de salida | 2083 | 2077 |
| Visitas a sinapsis por decisión | 1243.79 | 1229.97 |
| Actualizaciones de trazas STDP por decisión | 0 | 1147.69 |

**Nota:** las visitas a sinapsis se derivan de los spikes y el grado de salida actual. Son exactas si la topología no cambia durante la ventana medida. Las actualizaciones STDP contabilizan los recorridos de sinapsis plásticas entrantes y salientes.

**Interpretación:** el benchmark separa coste de decisión, actualización de recompensa y coste combinado. No simula movimiento, colisiones ni cierre de episodios de GridWorld.

## Limitaciones de memoria

La memoria interna es una estimación basada en capacidades de contenedores. No incluye metadata del asignador ni fragmentación. El Working Set incluye el ejecutable, runtime y dependencias cargadas.
