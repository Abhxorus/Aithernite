# DRHEN Skill Lab 2.2 — herramientas de diagnóstico y comparación

## Cambios

- Nuevo panel `Comparador de modelos`: carga dos snapshots `.bin`, muestra topología y parámetros y evalúa ambos modelos en las cuatro tareas.
- La comparación usa copias congeladas, el mismo número de episodios y semillas de entorno emparejadas por tarea.
- Nuevo panel `Diagnóstico neuronal`: histogramas de frecuencia estimada de disparo y pesos sinápticos, peso medio, cantidad plástica, saturación, crecimiento y poda.
- El campo `Ruta para guardar cerebro` permite guardar varios snapshots con nombres distintos sin sobrescribir el anterior.
- El comparador infiere topología de los roles/capas y admite distintos tamaños del pool oculto manteniendo el contrato sensorial/motor actual.

## Límites de compatibilidad

El formato actual es DRHN v5. Contiene parámetros de `Network`, roles, capas, pesos y estado neuronal. No contiene el `AgentConfig` completo (por ejemplo, `window_ticks`, `max_rate`, codificación sensorial o configuración de recompensa). Para comparar modelos se reconstruye el agente con los valores estándar del Skill Lab y se sustituyen parámetros/topología recuperados del archivo.

No se cargan formatos binarios anteriores/nuevos automáticamente ni arquitecturas con distinta cantidad de entradas/salidas, tipos neuronales nuevos o un orden de capas distinto. Para introducir ALIF u otros modelos neuronales, el siguiente paso debe ser un formato de archivo versionado con identificador explícito de tipo neuronal y adaptadores/migraciones, no reinterpretar bytes antiguos.

## Validación realizada

- Compilación Linux del núcleo y herramientas headless: correcta.
- `core_tests`, `env_tests`, `skill_world_tests`, `inference_tests`: 4/4 correctas.
- `drhen_visualizer.cpp`: comprobación sintáctica C++20 con cabeceras SFML 3.1/ImGui incluidas: correcta.
- No se ejecutó la compilación gráfica MSVC/Windows en este entorno. Debe validarse en Windows 11.
- No se ejecutó `learning_tests` en esta validación, por ser la suite estadística lenta ya conocida.
