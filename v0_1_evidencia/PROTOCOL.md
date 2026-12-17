# DRHEN Gaming interchange protocol 0.1

Cada sesión tiene un UUID y un `summary.json`. `trajectory.jsonl` contiene un objeto JSON por decisión con `session_id`, `episode`, `step`, `observation`, `action`, `brain`, `feedback` y `next_observation`. `privileged_telemetry.jsonl` es un canal separado para estado interno del entorno que no se entrega al cerebro. `events.jsonl` registra inicio, final de episodio y actualizaciones de entrenamiento.

La interfaz común usa observaciones vectoriales normalizadas y acciones discretas indexadas contra `action_names` del conector. Los conectores pueden añadir imágenes sin cambiar el contrato base. Una futura versión del protocolo debe versionar explícitamente espacios de observación/acción, unidades, normalización, resolución de imagen y semántica temporal.

El intercambio de modelos se realiza en `lab_exchange/inbox/<brain_id>/`; resultados en `lab_exchange/outbox/<session_id>/`. Cada export contiene `lab_manifest.json` con hashes SHA-256.
