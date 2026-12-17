# D.R.H.E.N. — Fase 2.0: Skill Lab

## Objetivo

Skill Lab es un banco de pruebas independiente del cerebro. Su trabajo es crear tareas reproducibles, entrenar un agente en secuencia, evaluar copias congeladas del cerebro y guardar métricas comparables. En esta etapa no se añaden todavía memoria episódica, neurogénesis ni meta-plasticidad.

La referencia neuronal sigue siendo DRHEN 2.1: topología por defecto de 182 neuronas, 8 canales de entrada, 4 acciones y crédito enrutado.

## Tareas iniciales

Todas las tareas usan la misma interfaz sensorial de ocho canales:

- Canales 0–3: dirección relativa al objetivo actual (arriba, abajo, izquierda, derecha).
- Canales 4–7: dirección relativa al peligro (arriba, abajo, izquierda, derecha). En `navigate` permanecen en cero.

Acciones: arriba, abajo, izquierda y derecha.

| Nombre | Regla | Capacidad examinada |
|---|---|---|
| `navigate` | Alcanzar un objetivo sin peligro | Navegación básica |
| `avoid` | Alcanzar el objetivo sin tocar un peligro estático | Navegación condicionada por riesgo |
| `collect_return` | Alcanzar un recurso; el objetivo cambia al punto inicial y hay que volver | Secuencia de dos etapas y reutilización de navegación |
| `moving_hazard` | Alcanzar el objetivo evitando un peligro que se desplaza aleatoriamente | Adaptación a cambios temporales |

El mundo es una cuadrícula abierta con límites, sin paredes internas todavía. `collect_return` cambia el objetivo observado después de recoger el recurso; por sí solo no demuestra memoria episódica ni planificación simbólica. No se incluye aún exploración de zonas desconocidas, porque eso requiere observaciones de mapa y/o memoria que el cerebro actual no posee.

## Protocolo de evaluación

Para cada semilla:

1. Se crea un cerebro nuevo y se evalúan todas las tareas (etapa 0).
2. Opcionalmente se mide una política aleatoria como línea base.
3. Se entrena una tarea durante `--train-episodes` episodios.
4. Cada `--report-every` episodios se evalúa una copia congelada en esa tarea y se registra un punto de la curva de aprendizaje.
5. Al terminar la tarea, se evalúan todas las tareas en modo congelado.
6. Se pasa a la siguiente tarea sin reiniciar el cerebro.
7. Se repite la evaluación completa para construir una matriz de retención/transferencia.

La evaluación usa semillas de entorno distintas a las del entrenamiento. Para una misma semilla y tarea, conserva exactamente los mismos escenarios entre etapa 0 y etapas posteriores, y también entre SNN y política aleatoria. Así los cambios de éxito no se explican por haber recibido mapas más fáciles en una etapa.

## Qué significa «evaluación congelada»

`Agent::set_learning(false)` hace que `Network::tick` continúe integrando potencial, respetando períodos refractarios y propagando spikes, pero no actualice homeostasis ni genere nuevas modificaciones STDP/elegibilidad. Las trazas temporales pre/post decaen con el tiempo, como corresponde a su dinámica temporal. `Agent::reward` no modifica el predictor de recompensa cuando el aprendizaje está desactivado. El evaluador usa una copia del `Network`, por lo que el agente de entrenamiento no se altera.

## Métricas del CSV

`drhen_lab` genera una fila por semilla, etapa, política y tarea evaluada:

- `success_pct`: episodios completados.
- `hazard_pct`: episodios terminados por colisión.
- `timeout_pct`: episodios agotados por límite de pasos.
- `collection_pct`: episodios en los que se recogió el recurso (solo relevante para `collect_return`).
- `mean_steps`, `mean_return`: eficiencia y recompensa acumulada.
- `hidden_hz`, `output_hz`: frecuencia media de disparo por neurona excitatoria de cada capa durante evaluación.
- `synapses`, `mean_weight`, `saturated_fraction`: estado de la red.
- `grown`, `pruned`: cambios estructurales reportados por el cerebro.
- `evaluation_type`: `baseline`, `learning_curve` o `retention`.
- `training_episodes_seen`: progreso de entrenamiento de la etapa correspondiente.

El `stage=0` representa el cerebro sin entrenar. Las etapas siguientes representan el cerebro después de cada tarea de entrenamiento. `trained_task` indica qué tarea se acaba de entrenar. La curva registra evaluaciones cortas cada bloque; la matriz de retención usa la cantidad completa de episodios indicada por `--eval-episodes`.

## Compilación y uso

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Prueba rápida:

```bash
./build/drhen_lab --seeds 2 --train-episodes 120 --eval-episodes 40 --csv reports/skill_lab_smoke.csv
```

Primera exploración más amplia:

```bash
./build/drhen_lab --seeds 10 --train-episodes 500 --eval-episodes 150 \
                  --report-every 100 --curve-eval-episodes 50 \
                  --csv reports/phase2_0_skill_matrix.csv
```

Desactivar la curva durante comparaciones costosas: `--report-every 0`.

Evaluación de una sola tarea:

```bash
./build/drhen_lab --sequence navigate,avoid --seeds 20 --train-episodes 1000 --eval-episodes 300 --csv reports/navigation_avoidance.csv
```

Se pueden pasar parámetros del agente existentes, por ejemplo `--window 40`, `--rate-target 0.005`, `--hidden 120` o `--credit routed`.

## Resultado de la primera batería (10 semillas)

Configuración: 10 semillas (1–10), 500 episodios de entrenamiento por tarea, 150 episodios por evaluación de retención y 50 por punto de curva cada 100 episodios. Las mismas instancias de evaluación se reutilizan por semilla/tarea en el cerebro inicial, etapas posteriores y política aleatoria. La evaluación del SNN usa una copia congelada.

| Tarea evaluada | SNN inicial | Tras navegación | Tras evasión | Tras recoger/regresar | Tras peligro móvil | Aleatorio inicial |
|---|---:|---:|---:|---:|---:|---:|
| Navegación | 28.1 % | 99.9 % | 98.4 % | 100.0 % | 100.0 % | 36.4 % |
| Evasión | 20.0 % | 68.8 % | 90.0 % | 91.3 % | 91.3 % | 27.7 % |
| Recoger y regresar | 4.7 % | 50.7 % | 85.1 % | 85.2 % | 86.6 % | 7.9 % |
| Peligro móvil | 22.5 % | 71.4 % | 91.0 % | 91.1 % | 92.8 % | 26.3 % |

En la comparación emparejada entre el estado inicial y la etapa final, las 10 semillas mejoraron en las cuatro tareas. Las ganancias medias fueron +71.9, +71.3, +81.9 y +70.3 puntos porcentuales, respectivamente. En `collect_return`, el promedio de episodios que recogieron el recurso al final fue 92.2 %; el éxito completo también exige volver al origen.

La primera tarea ya transfiere parte de la política hacia otras tareas. Después del entrenamiento de evasión, el rendimiento medio de evasión sube de 68.8 % a 90.0 %, mientras las otras tareas se mantienen altas. La curva por bloques permite ver la adquisición dentro de cada etapa, no solamente el resultado final.

Estos números son evidencia de que el Skill Lab funciona y de que DRHEN aprende una política direccional reutilizable en esta familia de tareas. **No demuestran habilidades generales, memoria episódica, planificación ni autoorganización.** El entorno es abierto, usa señales direccionales compartidas y no contiene paredes internas; por eso, una regla simple de acercamiento al objetivo y evitación del peligro puede explicar buena parte del rendimiento. La topología permaneció fija: 182 neuronas, sin crecimiento ni poda.

## Límites y siguientes ampliaciones del laboratorio

1. Añadir mapas con paredes internas y sensores de obstáculos; requerirá ampliar de forma controlada la interfaz sensorial/topología.
2. Añadir tareas con varios recursos, puertas/llaves y objetivos con dependencias para probar secuencias más largas.
3. Añadir particiones estrictas de mapas/semillas para evaluar generalización sin solapamiento.
4. Registrar curvas por bloques de entrenamiento, no solo resultados al final de cada etapa.
5. Incorporar pruebas de ablación de memoria, plasticidad estructural y meta-plasticidad cuando esos mecanismos existan.
6. Comparar agentes con presupuestos equivalentes de episodios, neuronas, sinapsis y tiempo de CPU.

## Criterio de uso

Skill Lab mide capacidades observables; no diagnostica por sí mismo la causa interna de una mejora. Para atribuir una mejora a memoria, estructura o meta-plasticidad será necesario comparar variantes con ablaciones y controles, manteniendo iguales las tareas, semillas y presupuestos.
