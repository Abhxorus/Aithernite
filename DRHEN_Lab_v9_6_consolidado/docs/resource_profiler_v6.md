# DRHEN Resource Profiler v6: episodios persistentes

## Objetivo

La v6 añade un perfilador de episodios reales de `SkillWorld`. Complementa el microbenchmark y la comparación emparejada de `Agent` de v5 con dos trayectorias persistentes:

- **Inferencia congelada:** el agente permanece vivo entre episodios con `set_learning(false)`. No recibe `reward()` ni llama a `record_episode_result()`.
- **Entrenamiento continuo:** otro agente parte del mismo modelo y semilla, permanece vivo entre episodios, recibe la recompensa real de cada paso y registra el resultado al cerrar cada episodio.

Ambos modos usan la misma semilla de mundo para cada índice de episodio. Sus trayectorias pueden divergir porque toman acciones distintas. Se alterna qué modo se ejecuta primero por episodio para reducir sesgos sistemáticos de orden.

## Métricas

`skill_episodes.csv` registra por episodio:

- Éxito, colisión con peligro, timeout, recolección, pasos y recompensa acumulada.
- Tiempo de episodio completo.
- Tiempo acumulado y distribución de latencia de `Agent::act`.
- Tiempo de `Agent::reward` (solo entrenamiento).
- Tiempo de `SkillWorld::step` y de `record_episode_result`.
- Spikes por capa/rol y visitas sinápticas estimadas.
- Neuronas/sinapsis iniciales y finales, nacimientos, podas y memoria interna estimada.

`skill_decisions.csv` registra cada decisión individual con acción, recompensa y tiempos de agente, entorno y actualización de recompensa.

`skill_episode_summary.json` contiene configuración, tamaño en disco, Working Set del proceso y agregados por modo. `summary.md` ofrece una lectura resumida.

## Uso en Windows

```powershell
cmake -S . -B build -A x64 -DDRHEN_BUILD_VISUALIZER=ON
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure -E learning_tests

.\build\Release\drhen_episode_profile.exe .\reports\model_a.bin `
  --episodes 30 --task navigate --max-steps 60 `
  --out .\reports\episodes_model_a_navigate_01
```

Tareas disponibles: `navigate`, `avoid`, `collect_return`, `moving_hazard`.

Parámetros opcionales: `--episodes`, `--task`, `--max-steps`, `--width`, `--height`, `--seed` y `--out`. La herramienta rechaza una carpeta de salida que ya contenga archivos, para evitar sobrescribir resultados previos.

## Interpretación y límites

- Los parámetros de `Network` se cargan del `.bin`; la topología se infiere mediante el contrato de Skill Lab. Los campos de `AgentConfig` que no se serializaron usan valores predeterminados y quedan documentados en el JSON.
- Los episodios son ejecuciones reales del `SkillWorld`, no patrones sensoriales sintéticos. No incluyen renderizado, física gráfica ni interacción humana.
- La inferencia es una trayectoria persistente congelada durante todos los episodios. El entrenamiento es otra trayectoria persistente que aprende entre pasos y episodios.
- Los tiempos de episodio incluyen llamadas del agente, entorno y recompensas; sus componentes se informan por separado.
- Las visitas sinápticas se estiman a partir de spikes y grado de salida de la topología final del episodio. Si la topología cambia, `topology_unchanged=0` advierte que la estimación no reconstruye cada estado intermedio.
- La memoria interna se estima por capacidad de contenedores. Working Set mide el proceso completo, no memoria exclusiva de la red.
- No se mide energía eléctrica, instrucciones de CPU, GPU ni RAM privada exacta por objeto.
