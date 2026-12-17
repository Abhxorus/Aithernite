# Resource Profiler v6: notas de versión

- Nuevo ejecutable `drhen_episode_profile`.
- Añade inferencia congelada persistente y entrenamiento continuo sobre episodios reales de SkillWorld.
- Usa semillas de mundo emparejadas por episodio y alterna el orden de ejecución entre modos.
- Genera `skill_episodes.csv`, `skill_decisions.csv`, `skill_episode_summary.json` y `summary.md`.
- Registra latencias de `Agent::act`, `Agent::reward`, `SkillWorld::step` y `record_episode_result`, además de recompensas, éxitos, peligros, timeouts, spikes y cambios estructurales.
- Incluye una prueba de integración `episode_profile_smoke` en CTest.
- Rechaza directorios de salida no vacíos para proteger informes anteriores.
