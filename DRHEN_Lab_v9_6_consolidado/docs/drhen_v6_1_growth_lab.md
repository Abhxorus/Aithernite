# DRHEN v6.1 — Growth Lab y trazabilidad visual

## Cambios del visualizador

- **Nuevo cerebro** abre un cuadro con cantidad inicial de neuronas ocultas excitatorias e inhibitorias. Los valores se aplican a la nueva topología; los puertos de entrada y salida siguen definidos por Skill Lab. Se deriva una semilla nueva SplitMix64 y se incrementa el identificador de generación. El panel muestra generación, semilla, neuronas y sinapsis actuales para que el cambio sea visible.
- La vista de red permite seleccionar una neurona con clic. La selección sincroniza el inspector, resalta el nodo y permite consultar UID, tipo LIF/ALIF, rol, potencial, umbral, frecuencia, spikes y sus conexiones.
- Las neuronas nuevas se dibujan en una banda dinámica independiente. Las podadas permanecen como slots históricos y no se dibujan como conexiones activas.
- El panel evolutivo conserva los controles previos. El modo conservador sigue exigiendo G y estancamiento STDP. El botón **Activar prueba exploratoria de crecimiento** omite temporalmente la puerta G, pero no elimina la coactividad, límites de fan-in/fan-out ni los presupuestos globales.

## Presupuesto de la prueba exploratoria del visualizador

Al activar la prueba, el panel aplica como máximo:

- 1 neurona nueva por evento estructural.
- 4 sinapsis nuevas por evento.
- Intervalo estructural mínimo de 512 ticks.
- Hasta 32 slots neuronales adicionales respecto a la topología actual.
- Hasta 1,024 sinapsis vivas adicionales respecto al grafo actual.
- Umbral de coactividad de 1.5.

Los límites pueden revisarse en el panel después de activar el modo. La puerta G continúa disponible para restaurar el modo conservador. La opción de crecimiento es un permiso para intentar crecer, no una garantía: tienen que existir pares correlacionados que superen el umbral y recursos dentro de los límites.

## Informes del visualizador

Cada sesión escribe:

- `episodes.csv`: métricas de rendimiento, tamaño del grafo, contadores de crecimiento/poda y valores G/E/S/C/P por episodio.
- `structural_events.csv`: tick, tipo de evento, UID de neurona, UID relacionado y valor del evento para cada sinapsis creada/podada y neurona nacida/podada.
- `spikes.csv`: spikes por decisión.
- `experiment_manifest.json`: semilla, generación, topología y configuración evolutiva.
- `summary.md`: población inicial/final, nacimientos, muertes, sinapsis creadas/podadas, política, puerta G y estado de estancamiento.

## CLI A/B/C/D

El experimento conserva el modo conservador como predeterminado. Para hacer una prueba controlada que permita el crecimiento sin esperar a que G lo autorice:

```bash
./build/drhen_train --abcd reports/abcd_growth --abcd-episodes 80 --retention-episodes 10 --seed 17 --growth-exploratory
```

El mismo flag está disponible en `drhen_lab`. En modo exploratorio se fijan umbrales/presupuestos de prueba: coactividad 1.5, intervalo 512 ticks, 1 nacimiento por evento, 4 sinapsis por evento, máximo 32 slots neuronales adicionales y máximo 1,024 sinapsis vivas adicionales. El manifiesto guarda esos valores y `summary.md` señala que G fue omitido.

Cada grupo incluye también `structural_events_A.csv` ... `structural_events_D.csv`, además de los CSV por episodio, modelos, retención y comparación agregada.

## Prueba reproducible incluida

`reports/growth_exploratory_smoke/` conserva una corrida de humo con semilla 17, 80 episodios por tarea y grupo (320 episodios por grupo), y 10 episodios congelados de retención por tarea. Los resultados estructurales fueron:

| Grupo | Éxito | Nacimientos | Muertes | Sinapsis creadas | Sinapsis podadas |
|---|---:|---:|---:|---:|---:|
| A fijo | 85.00% | 0 | 0 | 0 | 0 |
| B poda | 85.31% | 0 | 6 | 0 | 270 |
| C crecimiento | 83.13% | 17 | 0 | 530 | 0 |
| D crecimiento + poda | 83.13% | 12 | 17 | 672 | 266 |

La corrida confirma que el crecimiento y la neurogénesis ocurrieron y quedaron registrados. No demuestra mejora de aprendizaje: en este ensayo pequeño C/D no superaron A. Se requiere repetir con múltiples semillas y más episodios antes de extraer conclusiones.
