# D.R.H.E.N. Fase 2.1: asignación de crédito por acción

## Objetivo

Comprobar si el rendimiento estaba limitado principalmente por la ventana de decisión o por la asignación de crédito de la recompensa. Se modificó el agente para que una recompensa no refuerce por igual la elegibilidad de todas las acciones.

## Cambio implementado

El modo predeterminado es ahora `routed`:

1. El grupo de salida elegido recibe crédito 1.0; los demás grupos reciben 0.
2. Para cada neurona excitatoria oculta, se calcula la fracción de su peso excitatorio de salida que conecta con el grupo elegido:

   `credit[h] = weight_to_selected_action / weight_to_all_output_actions`

3. Cada sinapsis plástica modula su cambio por el crédito de su neurona postsináptica:

   `delta_weight = learning_rate * dopamine * eligibility * post_credit`

4. Después de cada recompensa se consume la elegibilidad. Los potenciales de membrana y las trazas STDP pre/post siguen activos; no se reinicia el estado neuronal.
5. La normalización entrante sigue aplicada a las neuronas cuyos pesos sí cambiaron.

La relevancia oculta es una aproximación de un salto basada en conexiones excitatorias directas a los grupos de salida. No es una medición causal perfecta y no propaga relevancia por todo el grafo recurrente.

El modo histórico sigue disponible con `--credit global`. Para aislar la limpieza de elegibilidad sin enrutar el crédito: `--credit global --clear-eligibility`.

## Comparación principal

Entorno: GridWorld predeterminado. 20 semillas emparejadas (1 a 20), 1,500 episodios por semilla; tasa calculada en los últimos 300 episodios de cada entrenamiento. Las tres variantes usan las mismas semillas de cerebro y entorno. Porcentajes por semilla conservados con dos decimales.

| Variante | Media | Mediana | Mínimo | Máximo | Desv. estándar |
|---|---:|---:|---:|---:|---:|
| Global histórico | 83.30 % | 83.67 % | 77.00 % | 87.00 % | 2.54 |
| Global + consumir elegibilidad | 84.65 % | 85.34 % | 78.67 % | 90.67 % | 3.48 |
| Crédito enrutado | **89.42 %** | **89.33 %** | **85.67 %** | **93.00 %** | **2.00** |

### Comparaciones pareadas por semilla

- Global + consumir elegibilidad frente al global histórico: mejora media de **+1.35 puntos porcentuales**; IC 95 %: **−0.47 a +3.17**; prueba t pareada `p = 0.137`. No hay evidencia suficiente para decir que limpiar trazas, por sí solo, explique la mejora.
- Crédito enrutado frente al global histórico: mejora media de **+6.12 puntos**; IC 95 %: **+5.06 a +7.18**; `p = 2.31e-10`. El modo enrutado superó al global en **20 de 20 semillas**.
- Crédito enrutado frente a global + consumir elegibilidad: mejora media de **+4.77 puntos**; IC 95 %: **+3.16 a +6.37**; `p = 5.84e-06`. El modo enrutado superó la variante de limpieza global en **20 de 20 semillas**.

Los intervalos y pruebas usan porcentajes medidos por semilla y una t pareada. Son evidencia fuerte para este entorno/configuración, no una garantía de generalización a tareas distintas.

## Resultados por semilla

Valores en porcentaje, últimos 300 episodios:

| Semilla | Global | Global + clear | Routed |
|---:|---:|---:|---:|
| 1 | 83.67 | 80.67 | 86.00 |
| 2 | 83.33 | 84.67 | 88.33 |
| 3 | 80.33 | 86.00 | 88.33 |
| 4 | 81.67 | 87.33 | 88.33 |
| 5 | 87.00 | 80.00 | 92.00 |
| 6 | 83.67 | 83.33 | 93.00 |
| 7 | 84.00 | 87.67 | 89.00 |
| 8 | 86.67 | 87.67 | 90.67 |
| 9 | 86.67 | 87.00 | 89.67 |
| 10 | 85.33 | 90.67 | 91.33 |
| 11 | 81.67 | 83.00 | 87.67 |
| 12 | 85.00 | 78.67 | 88.00 |
| 13 | 85.00 | 87.33 | 89.67 |
| 14 | 77.00 | 80.67 | 85.67 |
| 15 | 84.00 | 88.33 | 92.00 |
| 16 | 85.33 | 82.67 | 91.33 |
| 17 | 80.00 | 82.67 | 91.33 |
| 18 | 82.00 | 88.67 | 89.33 |
| 19 | 82.00 | 86.00 | 88.67 |
| 20 | 81.67 | 80.00 | 88.00 |

## Adaptación al cambio de reglas

Prueba adicional reducida: 5 semillas, 1,200 episodios por estación, últimos 200 medidos; secuencia `normal:1200,mirrored:1200,swapped:1200,normal:1200`. Los resultados de esta ejecución se imprimieron redondeados a porcentaje entero.

| Variante | Normal | Acciones invertidas | Valencia invertida | Regreso a normal |
|---|---:|---:|---:|---:|
| Global histórico | 80.0 % | 82.0 % | 81.6 % | 77.0 % |
| Crédito enrutado | **87.8 %** | 83.0 % | **86.4 %** | **85.8 %** |

Por semilla:

- Global: `86/86/82/86`, `74/78/86/71`, `80/79/88/78`, `76/82/78/70`, `84/85/74/80`.
- Routed: `90/82/82/93`, `83/73/90/80`, `90/88/86/92`, `88/86/84/83`, `88/86/90/81`.

La variante enrutada no fue superior en todas las fases/semillas (por ejemplo, acciones invertidas quedó casi igual). La muestra es pequeña: sirve para descartar una regresión obvia de readaptación, no para proclamar que la arquitectura ya resolvió el aprendizaje continuo.

## Verificación

Compilación: CMake Release, C++20, g++ en Linux.

`ctest --test-dir build --output-on-failure`: **3/3 objetivos pasaron**. Las suites contienen 30 pruebas de núcleo, 11 de entorno y 9 de aprendizaje (50 pruebas en total). Se añadieron pruebas para:

- crédito solo a la salida seleccionada;
- consumo de elegibilidad después de recompensa;
- validación del tamaño del vector de crédito;
- estabilidad estadística del modo enrutado;
- modo enrutado como configuración predeterminada.

## Conclusión

El diagnóstico de asignación global de crédito queda respaldado por esta batería. Limpiar la elegibilidad sin cambiar el crédito solo aportó una mejora pequeña e incierta; enrutar el crédito hacia la acción elegida produjo una mejora grande, consistente y estadísticamente clara en el GridWorld actual.

## Problemas deliberadamente no mezclados con este experimento

- La selección sigue siendo aleatoria cuando todas las salidas registran cero spikes. No añadí una ventana adaptativa para no mezclar dos intervenciones en esta comparación.
- La predicción de recompensa (`expected_`) continúa siendo una media móvil global, no un crítico por estado/acción ni un TD-error.
- El guardado sigue serializando el estado de `Network`, pero no todo el estado de `Agent` (baseline de recompensa, escala de dopamina y RNG del agente). Reanudar un entrenamiento no es todavía un checkpoint exacto del agente.
- La plasticidad estructural sigue desactivada por defecto.
- No se modificaron recompensas, moldeado, 5 Hz ni la ventana base de 40 ticks.

Estos puntos quedan para experimentos separados, con su propia línea base.
