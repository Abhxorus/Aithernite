# DRHN v7 — Retardos sinápticos y compartimentos reservados

Primer paso de la ruta C (DRHEN nativo con e-prop, con backprop como referencia externa).
Objetivo: que una sola neurona pueda distinguir **cuándo** llegan sus entradas, no solo cuántas.

## Qué cambia

| Elemento | v6 | v7 |
|---|---|---|
| Retardo de transmisión | 1 tick fijo | 1–255 ticks por sinapsis (`Synapse::delay`) |
| Compartimento destino | — | `Synapse::compartment`, solo `0` = soma (reservado para dendritas) |
| STDP | traza presináptica de la neurona | con retardo > 1, traza en el punto de llegada (`arrival_trace`) |
| Spikes en tránsito | no existían | se guardan y se restauran al cargar |
| Formato | DRHN v6 | DRHN v7; `load` acepta v5, v6 y v7; `save` siempre escribe v7 |

## Semántica exacta

Un spike emitido en el tick `t` por una sinapsis con retardo `d` se procesa en la fase de
propagación del tick `t + d − 1`, exactamente como si la presináptica hubiera disparado
entonces con retardo 1. Por lo tanto llega a la membrana en `t + d`. Con `d = 1` el código
toma el camino histórico, sin pasar por el anillo de eventos.

Consecuencias para el aprendizaje:

- **Potenciación**: cuando dispara la postsináptica, la sinapsis retardada usa la traza de
  sus *llegadas*, no de las emisiones. Un spike que todavía no llegó no cuenta como causal.
- **Depresión**: se aplica en el momento de la llegada, comparando con la traza post.
- **Evaluación congelada**: la entrega ocurre igual; no se tocan trazas ni elegibilidad.

Los spikes en tránsito de una sinapsis podada se descartan aunque su id se reutilice
(se comparan `created_tick` y el tick de emisión).

## API

```cpp
net.add_synapse(pre, post, peso, plastica, /*delay=*/5);       // compartimento 0 implícito
net.set_synapse_delay(id, 12);   // los spikes ya emitidos conservan su llegada
net.pending_delayed_spikes();     // spikes en tránsito
net.max_synaptic_delay();

TopologySpec spec;
spec.delay_hid_hid_min = 2;       // retardos uniformes por proyección plástica
spec.delay_hid_hid_max = 20;      // con min = max = 1 la red es la histórica
```

Los retardos de la topología se sortean con un RNG propio: activar un rango no cambia quién
se conecta con quién ni los pesos iniciales, de modo que la comparación con y sin retardos
es emparejada.

## Verificación de no regresión

- Huella FNV de spikes por tick, acciones, pesos, elegibilidad y contadores, sobre: un cerebro
  v5 (`model_a.bin`), dos v6 (crecimiento y evolución de tamaño), un cerebro nuevo y una
  ejecución con evolución estructural completa (neurogénesis y poda). **Idéntica** entre
  v6.1.2 y v7.
- `drhen_lab --seeds 2 --train-episodes 120 ...`: CSV idéntico byte a byte.
- CTest: 10/10 suites, incluida `delay_tests` (11 casos nuevos).
- Coste: ~1 % más por tick con todos los retardos en 1 (13.0 → 13.2 µs en `model_a.bin`,
  Linux/g++). Validar en MSVC.

## Límites conocidos

- `compartment != 0` se rechaza: el byte existe en el formato, pero las dendritas aún no tienen
  dinámica. Un archivo v7 con compartimentos produce un error explícito.
- Los retardos no son aprendibles todavía (se fijan al crear o con `set_synapse_delay`).
- La neurogénesis y la sinaptogénesis crean sinapsis con retardo 1.
- La traza de llegada usa `std::pow`; la reproducibilidad exacta entre compiladores no está
  garantizada para redes con retardo > 1 (como ya ocurría con las tablas `std::exp`).
- El visualizador todavía no muestra el retardo en el explorador de sinapsis.
