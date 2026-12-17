# DRHEN Resource Profiler v4 — Release notes

## Cambios principales

- Comparación emparejada por decisión: inferencia y entrenamiento parten de copias idénticas del mismo checkpoint canónico.
- La copia incluye estado neuronal, pesos, trazas, elegibilidad y RNG.
- La copia/restauración se excluye expresamente de los tiempos cronometrados.
- La trayectoria canónica avanza solo por la rama de entrenamiento.
- La inferencia se interpreta como una medición congelada contrafactual de un paso por checkpoint, no como una trayectoria congelada persistente.
- Se conserva la alternancia del orden de medición.
- Los contadores de actividad se calculan después de cada `act` y fuera de la ventana cronometrada.
- El esquema JSON pasa a `drhen.resource_profile.v4`.

## Validación de desarrollo

- GCC 14.2, C++20: núcleo y ejecutables headless compilados correctamente.
- `core_tests`, `env_tests`, `skill_world_tests`, `inference_tests`: 4/4 aprobadas.
- Smoke test con `model_a.bin`, 1.000 decisiones: informes CSV/JSON/Markdown generados.
- JSON v4 parseado correctamente.
- En smoke test de desarrollo, el benchmark emparejado mostró mayor coste de `Agent::act` con plasticidad y un coste adicional de `Agent::reward`, coherente con el trabajo adicional esperado. Esos tiempos son solo una verificación de funcionamiento en el entorno de desarrollo, no una referencia para Windows.
- Compilación gráfica MSVC/Windows: pendiente de validación en el equipo del usuario.
- `learning_tests`: no incluidas en esta validación.

## Límites

El benchmark utiliza observaciones y recompensas sintéticas, no episodios completos de SkillWorld. Los parámetros de `AgentConfig` que no están en el archivo del cerebro se reconstruyen con valores predeterminados. La inferencia emparejada no mide throughput sostenido de una trayectoria congelada; para eso se requiere un benchmark de despliegue separado.
