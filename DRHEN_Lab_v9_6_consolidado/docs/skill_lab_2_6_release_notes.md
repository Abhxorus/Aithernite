# D.R.H.E.N. Skill Lab 2.6

## Novedades

- Entrenamiento paralelo real de los modelos A y B desde el visualizador.
- Cada modelo usa un `Agent`, `Network`, `SkillWorld` y RNG neuronal independiente.
- Ambos modelos usan la misma semilla de entorno para emparejar episodios y facilitar comparaciones; sus semillas neuronales son distintas.
- Inicio individual o simultáneo, pausa y reanudación por slot, y límite configurable de episodios.
- Guardado automático del cerebro entrenado al archivo cargado en su slot.
- Informe independiente por slot en `reports/parallel_.../`, con `episodes.csv` y `summary.md`.
- La evaluación congelada A/B permanece separada y puede ejecutarse después del entrenamiento para comparar los modelos actualizados.
- Protección contra cargar A y B desde la misma ruta cuando se intenta entrenar ambos.

## Límites

- Cada slot entrena una única tarea, seleccionada en el laboratorio al iniciar el entrenamiento. El currículo paralelo independiente queda para una fase posterior.
- El guardado final sobrescribe el `.bin` asociado al slot. Conserva una copia del modelo antes de iniciar si deseas mantener la versión original.
- El panel gráfico se comprobó sintácticamente en este entorno; la ejecución visual definitiva requiere Windows 11/MSVC.

## Verificación

- Compilación Release del núcleo y aplicaciones de consola en Linux: correcta.
- 4 suites rápidas aprobadas: core, entorno, SkillWorld e inferencia.
- `learning_tests` (suite estadística lenta) no se ejecutó en esta pasada.
- `apps/drhen_visualizer.cpp`: comprobación C++20 `-fsyntax-only` con SFML/ImGui incluida: correcta.
