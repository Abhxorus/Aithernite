# Comparación de tamaño de cerebro en navegación

Comando reproducible:

```bash
./build/drhen_lab --size-compare reports/size_compare_navigation \
  --size-episodes 200 --small-hidden 40 --small-hidden-i 10 \
  --large-hidden 240 --large-hidden-i 60 --size-window 25 --seed-start 1
```

El ensayo compara un cerebro pequeño (40 excitatorias y 10 inhibitorias ocultas) con uno grande
(240 excitatorias y 60 inhibitorias ocultas). Ambos mantienen los mismos sensores (8), acciones
(4 grupos de 5 salidas), mundo 8×8, límite de 60 pasos y configuración de aprendizaje.

Los dos mundos se inicializan con la misma semilla, por lo que los episodios corresponden a los
mismos escenarios. Cada cerebro mantiene su propio estado de aprendizaje. Se alterna cuál se
procesa primero en cada episodio para reducir el sesgo por orden de ejecución.

La plasticidad sináptica ordinaria (STDP + dopamina) está activa. La plasticidad estructural se
apaga deliberadamente para que las diferencias correspondan al tamaño inicial, no a neurogénesis,
sinaptogénesis o poda.

## Archivos de salida

- `episodes_small.csv`, `episodes_large.csv`: resultados detallados por episodio.
- `learning_curve.csv`: métricas de ventanas móviles.
- `size_comparison.csv`: resultados agregados, tamaño y coste.
- `paired_outcomes.csv`: episodios ganados/perdidos por cada grupo en escenarios emparejados.
- `model_small.bin`, `model_large.bin`: cerebros entrenados.
- `experiment_manifest.json`: configuración del ensayo.
- `summary.md`: informe legible.

La memoria estimada usa 160 bytes por neurona activa y 64 bytes por sinapsis activa; se registra
separadamente el tamaño real serializado. La convergencia se define como la primera ventana móvil
de 25 episodios con al menos 80% de éxitos.
