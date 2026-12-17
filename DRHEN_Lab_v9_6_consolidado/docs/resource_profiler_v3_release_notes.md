# DRHEN Resource Profiler v3 — Release notes

## Validación de desarrollo

- Compilación C++20 del núcleo y ejecutables headless con GCC 14.2: correcta.
- `core_tests`, `env_tests`, `skill_world_tests`, `inference_tests`: 4/4 aprobadas.
- Smoke test de `drhen_profile` con `model_a.bin`: correcto.
- JSON `drhen.resource_profile.v3`: parseado correctamente.
- Los informes Markdown, CSV y JSON incluyen métricas de actividad por modo.
- Compilación gráfica MSVC/Windows: pendiente de validación en el equipo del usuario.

## Cambios principales

- Calentamiento idéntico y emparejado con plasticidad activa para ambos agentes.
- Congelación de inferencia solo después del calentamiento común.
- Orden de medición alternado por decisión.
- Nuevas métricas derivadas de los deltas de `spike_totals` y de los grados sinápticos.
- `resource_profile.json` pasa al esquema `drhen.resource_profile.v3`.

## Límites conocidos

Los contadores de visitas a sinapsis se consideran exactos cuando la topología permanece sin cambios durante la ventana medida. Si hay crecimiento o poda, la adyacencia final no reconstruye el grado histórico de cada spike. El benchmark continúa usando observaciones y recompensas sintéticas, no episodios completos de SkillWorld.
