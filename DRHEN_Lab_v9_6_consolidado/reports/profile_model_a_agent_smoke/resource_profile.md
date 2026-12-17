# DRHEN Resource Profile v2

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
| Working Set antes/después | 1843200 / 2457600 | Sistema operativo |
| Working Set máximo | 2637824 | Sistema operativo |

## Microbenchmark de Network

- Ticks: 20000
- Tiempo: 0.10984 s
- Tiempo medio por tick: 5491.98 ns

**Alcance:** mide `Network::tick` sin spikes externos. No equivale a latencia de decisión de `Agent::act`.

## Benchmark de Agent

- Decisiones medidas: 200 por modo
- Calentamiento: 100 decisiones por modo (fuera del tiempo medido)
- Ventana: 40 ticks/decisión
- Entradas: 8 (topología Skill Lab inferida)
- Plasticidad estructural habilitada en el modelo: no
- Configuración: parámetros `Network` cargados del `.bin`; puertos inferidos; campos de `AgentConfig` no serializados usan valores predeterminados.
- Estímulos: patrones one-hot cíclicos sintéticos; el RNG de codificación sensorial sigue activo.
- Recompensa de entrenamiento: +1.0 cada cuarta decisión y -0.25 en las demás.

| Etapa | Media (µs) | Mediana (µs) | p95 (µs) | p99 (µs) |
|---|---:|---:|---:|---:|
| Inferencia: Agent::act con aprendizaje congelado | 179.058 | 124.416 | 308.002 | 780.05 |
| Entrenamiento: Agent::act con plasticidad | 163.784 | 143.485 | 256.676 | 362.524 |
| Actualización: Agent::reward | 42.6603 | 37.967 | 70.095 | 154.762 |
| Entrenamiento total: act + reward | 206.444 | 183.085 | 317.557 | 430.175 |

- Sinapsis al inicio de medición de entrenamiento: 4710
- Sinapsis al final: 4710
- Sinapsis creadas durante la medición: 0
- Sinapsis podadas durante la medición: 0
- Distribución de acciones (inferencia): [49, 55, 41, 55]
- Distribución de acciones (entrenamiento): [51, 39, 58, 52]

**Interpretación:** el benchmark separa coste de decisión, actualización de recompensa y coste combinado. No simula movimiento, colisiones ni cierre de episodios de GridWorld.

## Limitaciones de memoria

La memoria interna es una estimación basada en capacidades de contenedores. No incluye metadata del asignador ni fragmentación. El Working Set incluye el ejecutable, runtime y dependencias cargadas.
