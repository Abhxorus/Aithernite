# Hipótesis: autorregulación del tamaño neuronal

## Pregunta

¿Tres cerebros que empiezan con poblaciones ocultas de distinto tamaño (40E/10I, 120E/30I y 240E/60I) tienden a desarrollar una cantidad similar de neuronas cuando aprenden la misma tarea?

La predicción intuitiva es que el cerebro pequeño necesitará neurogénesis y el grande podrá eliminar unidades redundantes. Para no imponer el resultado, los tres grupos utilizan la misma política estructural completa. La diferencia entre modos es únicamente si la puerta G puede bloquear el crecimiento.

## Diseño

- Tarea: `navigate`, mundo 8x8, máximo 60 pasos.
- 5 semillas emparejadas (1-5).
- 200 episodios por tamaño y semilla: 3,000 episodios por modalidad.
- Grupos: pequeño 40E/10I; intermedio 120E/30I; grande 240E/60I.
- STDP + dopamina siguen activos.
- Política: `StructuralFull` (sinaptogénesis, neurogénesis excitatoria, poda sináptica y poda neuronal).
- Presupuestos por cerebro: hasta 32 slots neuronales adicionales y 1,024 sinapsis adicionales; 1 neurona y 4 sinapsis como máximo por evento.
- Coactividad mínima: 1.5; intervalo estructural: 512 ticks.
- Poda por inactividad: 20,000 ticks; edad neuronal mínima: 1,000 ticks.
- G conservadora: umbral 0.45, dos evaluaciones elevadas consecutivas, ventana de 20 episodios.

Se ejecutaron dos modalidades con las mismas semillas:

1. **G conservadora:** la puerta G autoriza o bloquea neurogénesis/sinaptogénesis; la poda permanece activa.
2. **Exploratoria:** se omite la puerta G, manteniendo coactividad y presupuestos; es un control diagnóstico del motor, no la política conservadora de producción.

## Resultados: G conservadora

Media ± desviación estándar entre cinco semillas:

| Grupo | Éxito | E ocultas finales | Nacimientos | Muertes | Sinapsis creadas | Sinapsis podadas | Sinapsis finales |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pequeño | 83.60 ± 5.76% | 35.6 ± 1.95 | 0 | 4.4 | 0 | 85.2 | 716.0 |
| Intermedio | 89.60 ± 2.10% | 94.2 ± 4.38 | 0 | 25.8 | 0 | 1,189.6 | 3,516.2 |
| Grande | 92.30 ± 2.08% | 180.6 ± 5.68 | 0 | 59.4 | 0 | 5,030.2 | 11,423.0 |

La puerta G no autorizó crecimiento en ninguna de las 15 corridas. El máximo G medio por grupo (promediado entre máximos por semilla) fue 0.356 para pequeño, 0.428 para intermedio y 0.368 para grande, por debajo del umbral 0.45 en promedio. Hubo ventanas aisladas superiores al umbral, pero no se satisfizo el requisito conjunto de persistencia/estancamiento.

Las tres poblaciones redujeron su tamaño, y la poda fue mayor en el grupo grande. No hubo prueba de la predicción de crecimiento del cerebro pequeño bajo esta puerta G: el regulador no dejó que ocurriera.

## Resultados: control exploratorio (G omitida)

Media ± desviación estándar entre cinco semillas:

| Grupo | Éxito | E ocultas finales | Nacimientos | Muertes | Sinapsis creadas | Sinapsis podadas | Sinapsis finales |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pequeño | 79.20 ± 4.66% | 35.2 ± 2.28 | 11.6 | 16.4 | 759.8 | 137.4 | 1,423.6 |
| Intermedio | 88.70 ± 4.67% | 92.4 ± 6.66 | 14.2 | 41.8 | 547.8 | 1,331.6 | 3,922.0 |
| Grande | 91.10 ± 2.72% | 178.4 ± 7.80 | 11.6 | 73.2 | 450.4 | 5,250.4 | 11,653.2 |

Al omitir G, los tres grupos produjeron neuronas y sinapsis nuevas, además de podarlas. La poda neuronal superó los nacimientos en todos los tamaños. La diferencia entre poblaciones E ocultas iniciales era de 200 neuronas entre pequeño y grande; al final fue de 143.2 en promedio. Es una reducción de la distancia, pero los tamaños finales (35.2 vs. 178.4) siguen siendo muy distintos: no hubo convergencia a una población común.

La sinaptogénesis tuvo un efecto más marcado en el grupo pequeño: sus sinapsis medias aumentaron aproximadamente de 801 al inicio a 1,424 al final. En los grupos intermedio y grande, la poda sináptica superó a la creación y el total se redujo. Esto sí apunta a una reorganización dependiente del tamaño, pero no a una misma cantidad final de neuronas.

La modalidad exploratoria obtuvo menor éxito medio que la conservadora en esta prueba: 79.2% vs 83.6% en pequeño, 88.7% vs 89.6% en intermedio y 91.1% vs 92.3% en grande. No se debe interpretar como una comparación estadística definitiva de modos: es una muestra de cinco semillas y 200 episodios.

## Interpretación

1. **La prueba conservadora no comprobó la hipótesis de crecimiento**, porque G no autorizó ninguna neurogénesis.
2. **El motor exploratorio sí demostró que puede crear y podar estructura**, y el grupo pequeño produjo más sinaptogénesis por neurona inicial que el grande.
3. **La poda domina la dinámica neuronal neta** en el horizonte de 200 episodios: las tres poblaciones terminan más pequeñas.
4. **No se observó un atractor común de tamaño.** La distancia pequeño-grande se reduce modestamente, pero el grupo grande conserva unas cinco veces más neuronas E ocultas.
5. La población no es el único recurso que puede autorregularse: la cantidad de sinapsis del cerebro pequeño crece mientras la de las redes mayores se reduce. La organización de conexiones podría converger más rápido que el número de neuronas.

## Qué falta para una prueba más concluyente

- Repetir a 1,000–2,000 episodios por semilla y al menos 10 semillas.
- Calibrar G con datos: registrar por ventana `E`, `S`, `C`, `P`, cambio de pesos y autorización, no solo el valor final de G.
- Separar fallos persistentes de un simple cambio temporal de tarea; esta prueba solo usa navegación.
- Probar un presupuesto homeostático explícito o coste metabólico por neurona, si la hipótesis requiere que mantener unidades tenga un coste. Actualmente, la red no tiene una penalización energética continua que fuerce a minimizar la población activa.
- Evaluar los cerebros finales congelados con escenarios no vistos para descartar que la poda haya mejorado solo el rendimiento en los mapas de entrenamiento.

## Reproducción

```bash
# Puerta G conservadora
./build/drhen_lab --size-evolution reports/size_evolution_gated_5seeds \
  --size-episodes 200 --size-seeds 5 --seed-start 1

# Control diagnóstico, crecimiento permitido sin esperar G
./build/drhen_lab --size-evolution reports/size_evolution_exploratory_5seeds \
  --size-episodes 200 --size-seeds 5 --seed-start 1 --growth-exploratory
```

Cada carpeta contiene `episodes.csv`, `learning_curve.csv`, `structural_events.csv`, `per_run.csv`, `aggregates.csv`, `paired_outcomes.csv`, `experiment_manifest.json`, `summary.md` y cerebros finales en `models/`.
