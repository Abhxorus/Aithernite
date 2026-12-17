# DRHEN Skill Lab 2.0 — reporte de validación inicial

## Configuración

- Versión neuronal: DRHEN 2.1, sin cambios de topología ni reglas de aprendizaje.
- Tareas en secuencia: `navigate` → `avoid` → `collect_return` → `moving_hazard`.
- Semillas: 10 (1–10).
- Entrenamiento: 500 episodios por tarea y semilla.
- Curva: 50 episodios de evaluación congelada cada 100 episodios de entrenamiento.
- Matriz de retención: 150 episodios por tarea después de cada etapa.
- Escenarios de evaluación: idénticos por semilla y tarea entre el cerebro inicial, todas las etapas y la política aleatoria; separados del entrenamiento.
- Evaluación SNN: copia congelada, con semillas fijas para los generadores de entrada y ruido neuronal.
- Línea base adicional: política aleatoria sobre los mismos escenarios de evaluación.
- Mapa: 8×8, abierto, límite de 60 pasos.

## Rendimiento medio (%)

| Tarea evaluada | SNN inicial | Tras navegación | Tras evasión | Tras recoger/regresar | Tras peligro móvil | Aleatorio inicial |
|---|---:|---:|---:|---:|---:|---:|
| Navegación | 28.1 | 99.9 | 98.4 | 100.0 | 100.0 | 36.4 |
| Evasión | 20.0 | 68.8 | 90.0 | 91.3 | 91.3 | 27.7 |
| Recoger y regresar | 4.7 | 50.7 | 85.1 | 85.2 | 86.6 | 7.9 |
| Peligro móvil | 22.5 | 71.4 | 91.0 | 91.1 | 92.8 | 26.3 |

## Consistencia por semilla

Comparando el estado inicial con la etapa final, las diez semillas mejoraron en las cuatro tareas:

| Tarea | Ganancia media | Semillas que mejoraron | Rango final entre semillas |
|---|---:|---:|---:|
| Navegación | +71.93 puntos | 10/10 | 100 %–100 % |
| Evasión | +71.27 puntos | 10/10 | 85.33 %–96.67 % |
| Recoger y regresar | +81.87 puntos | 10/10 | 82.67 %–92.67 % |
| Peligro móvil | +70.27 puntos | 10/10 | 87.33 %–96.67 % |

En `collect_return`, la tasa media de recogida en la etapa final fue 92.2 %; el éxito completo exige además regresar al origen.

## Curvas de aprendizaje

Promedio de éxito en las evaluaciones cortas de 50 episodios, usando las mismas instancias de prueba:

| Tarea entrenada | 100 ep. | 200 ep. | 300 ep. | 400 ep. | 500 ep. |
|---|---:|---:|---:|---:|---:|
| Navegación | 97.6 % | 98.2 % | 97.4 % | 100.0 % | 99.8 % |
| Evasión | 89.8 % | 89.2 % | 91.4 % | 87.0 % | 89.2 % |
| Recoger y regresar | 85.8 % | 86.6 % | 85.2 % | 87.4 % | 86.4 % |
| Peligro móvil | 92.0 % | 93.8 % | 91.6 % | 92.8 % | 93.4 % |

Las curvas de las tareas posteriores empiezan con rendimiento alto porque el agente ya recibió entrenamiento en las tareas anteriores; esto es una medida de transferencia, no aprendizaje desde cero en esas etapas.

## Interpretación

1. El cerebro inicial rindió por debajo de la política aleatoria en promedio. Aún no tenía una política útil.
2. Tras entrenar navegación, mejoraron las otras tareas que usan las mismas señales direccionales. Es evidencia de transferencia de una política de aproximación al objetivo.
3. El entrenamiento de evasión elevó el resultado medio de evasión de 68.8 % a 90.0 % y mantuvo altas las otras tareas.
4. No se observó una caída grande de rendimiento al completar la secuencia; todas las semillas mejoraron frente a su propio punto de partida.
5. La topología se mantuvo fija: 182 neuronas y sin crecimiento/poda. Esta prueba no demuestra autoorganización neuronal ni meta-plasticidad.

## Limitaciones que impiden sobreinterpretar los resultados

- Solo se usó una familia de observaciones de 8 canales: dirección del objetivo y del peligro.
- El mundo es una cuadrícula abierta sin paredes internas, puertas, inventario ni múltiples recursos independientes.
- Los sensores codifican dirección, no distancia ni mapa espacial.
- `collect_return` cambia el objetivo observado tras recogerlo; no exige memoria episódica porque la posición del objetivo actual se entrega directamente al agente.
- El peligro móvil hace un paseo aleatorio simple; no es un adversario ni un obstáculo con intención.
- La transferencia puede explicarse en gran parte por la política compartida «moverse hacia el objetivo y apartarse del peligro». Todavía no demuestra abstracción de habilidades, planificación ni reutilización de módulos neuronales.
- La muestra contiene 10 semillas. Para afirmaciones más fuertes se ampliará a 20–30 y se usarán familias de mapas con topologías distintas.

## Conclusión

Skill Lab 2.0 funciona como infraestructura inicial: permite entrenamiento secuencial, curvas por bloques, evaluación congelada, comparación con azar, medición neuronal y matriz de retención/transferencia. DRHEN 2.1 aprende una política común que se transfiere entre estas cuatro variantes sencillas.

El siguiente cuello de botella del laboratorio es enriquecer las tareas para que requieran capacidades diferentes: paredes internas y sensores de obstáculos, varios recursos, puertas/llaves y dependencias entre objetivos. Solo entonces podremos distinguir una habilidad reutilizable de una regla direccional compartida.
