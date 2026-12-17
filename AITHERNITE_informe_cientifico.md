# Aithernite — Informe técnico de resultados experimentales

**Proyecto:** Aithernite (antes D.R.H.E.N., «Dynamic Research Heuristic Evolution Network»; en el código y en informes anteriores aparece como DRHEN).
**Fecha de corte:** 14 de diciembre de 2026.
**Estado:** investigación exploratoria, no revisada por pares, a escala de juguete (modelos de 1 a 40 mil parámetros, tareas sintéticas). Los resultados no se deben extrapolar a modelos de lenguaje reales.

---

## 0. Resumen ejecutivo

Este informe documenta, sin selección favorable, la línea de trabajo desde los modelos de espacio de estados (SSM) hasta la arquitectura experimental 3DSC («dimensión z de memoria»), el laboratorio de software que la sostiene y la herramienta de pruebas en juegos (Gaming).

**Lo que se midió y se sostiene:**

1. En un banco de cinco tareas secuenciales, el entrenamiento ingenuo olvida casi todo: Hyena termina con 0,279 de precisión media y 0,099 en las cuatro tareas ya vistas; el SSM multiescala con 0,400 y 0,258 (5 semillas).
2. Congelar parámetros por tarea (PackNet30) elimina el olvido (0,000, congelado verificado) con 0,885 de precisión media (3 semillas), a cambio de capacidad finita: tras la quinta tarea no queda capacidad libre.
3. La derivación de una configuración Z1 desde una base Z0 conserva Z0 exactamente (hash idéntico, reconstrucción bit a bit) y aprende una tarea muy parecida con pocos parámetros propios (≈910); con una tarea distinta hacen falta ≈3 600 (copia inversa) y no basta con 3 576 para asociación (2 semillas).
4. Una configuración guardada como diferencia respecto a Z0 **solo funciona sobre Z0**: aplicada a otra base cae al nivel del azar. Una configuración completa es portable y exacta.

**Lo que se midió y desmiente expectativas previas (resultados negativos):**

5. Frente a una línea base correcta (la red más pequeña que aprende cada tarea sola), **ninguna variante de PackNet o de derivación probada reduce la memoria**: cuatro de las cinco tareas caben en redes de 1 608 a 5 008 parámetros (13 232 en total, 52 928 B), mientras que PackNet30 usa 39 808 parámetros (159 232 B; 174 160 B con etiquetas). Los porcentajes de ahorro publicados antes en este proyecto (hasta 78 %) eran ciertos solo frente a cinco redes completas, una referencia inflada.
6. En redes compartidas pequeñas (10 576 a 21 520 parámetros) con el reparto fijo de PackNet30, ninguna configuración aprende las cuatro tareas resolubles con ≥0,95 en ambas semillas; con reparto por necesidad mejoran las tareas tardías pero se rompe la primera.
7. En la familia Hyena la asociación no supera 0,61 con ningún tamaño de red sola ni con ningún método de compartición (3 000 pasos). **El SSM multiescala sí la aprendió** en la etapa de cinco tareas (0,986 ± 0,028 tras su fase, 6 000 pasos, 5 semillas), por lo que el límite parece de la familia Hyena con este protocolo y no de la tarea.
8. El módulo de abstención/enrutamiento no cumplió los criterios fijados de antemano; su señal de novedad estructural funciona para marcadores o tokens nuevos y falla ante estructuras nuevas con marcador conocido.

**Conclusión de mayor impacto:** con las tareas actuales, un banco de redes mínimas independientes es la solución más ligera y precisa; las técnicas de compartición no han demostrado ventaja. Para que compartir pueda ganar hace falta un banco de tareas más difícil y con familias relacionadas, que todavía no existe.

---

## 1. Alcance, procedencia y convenciones

### 1.1 Qué es este informe
Una memoria técnica de experimentos reproducibles en C++ (laboratorio DRHEN) y de una herramienta Python para juegos. Cada cifra procede de un archivo incluido en el paquete de publicación (véase §9).

### 1.2 Procedencia de los datos
- **Etapa SSM** (fases A y B, ablación multiescala, estabilidad, paso 3 parcial) y la comparación Hyena/SSM de cinco tareas: ejecutadas en sesiones previas con el código del laboratorio incluido; informes en `ssm/` y `hyena/`.
- **Etapa Hyena de cinco tareas, pila congelada y 3DSC (M1, abstención, A, A2, A2b, A3, portabilidad, P1, P2, P3):** ejecutadas por el asistente de IA (Claude) en un contenedor Linux de nube, CPU, GCC 13.3, con dos procesos en paralelo en dos núcleos; sin GPU.
- **Gaming:** el código se escribió en el contenedor sin ViZDoom ni PyTorch de ejecución completa; las ejecuciones con ViZDoom las realizó el usuario en Windows. Los registros de la sesión de 30 episodios se conservan como evidencia sin modificar.

### 1.3 Convenciones de rigor
- Cada afirmación se rotula **[MEDIDO]**, **[CALCULADO]** (aritmética sobre tamaños medidos), **[INTERPRETACIÓN]** o **[HIPÓTESIS]**. Solo [MEDIDO] y [CALCULADO] son resultados.
- Los criterios de éxito se fijaron antes de ver los resultados en los experimentos A, A2, P2 y P3 (documentos de diseño incluidos). Las desviaciones están declaradas en cada informe.
- Con 2 semillas no se declara éxito si solo una funciona; se informan los valores por semilla.
- Las comparaciones de tiempo son orientativas: se corrieron dos procesos en paralelo.

---

## 2. Sistema y banco de tareas

**Laboratorio:** biblioteca de cabeceras C++20 (SNN, laboratorio de arquitecturas neuronales, controles TinyGPT/GRU/MLP, SSM selectivo, Hyena, `HyenaStackLM`) con pruebas automáticas. En este corte compila sin errores y pasan 15/15 pruebas de `ctest` más `learning_tests` (GCC 13.3, Linux).

**Modelos de secuencia:**
- `HyenaStackLM`: pila de capas Hyena (orden 2, filtro generado por FFN de ancho 16, convolución corta 3), vocabulario 16, cabezas de salida por tarea. Referencia: 6 capas, d_model 32, 5 cabezas = 39 808 parámetros (34 848 podables, 4 960 siempre activos).
- SSM selectivo multiescala (≈28 mil parámetros), TinyGPT y GRU como controles.

**Banco de tareas** (V = 16, marcadores 11–15): copy-48, copy-128, copia-inversa, asociación, recuperación. Azar ≈ 0,1 por símbolo. Copy-48 y copia-inversa tienen el mismo formato y longitud (57) y difieren solo en el marcador y el orden de salida (coinciden en el 9×10⁻⁵ de los ejemplos, los palíndromos).

**Métrica:** exactitud por símbolo en 200 secuencias de evaluación (también secuencia completa en algunos informes); forzado de profesor.

---

## 3. Resultados por línea

### 3.1 SSM, TinyGPT y GRU (etapa previa) [MEDIDO]
- **Barrido de tasa de aprendizaje** (2 semillas de validación, 2 000 pasos, ≈28 mil parámetros): mejores lr TinyGPT 1e-2 (charlm) y 1e-3–1e-2 (copia), SSM 3e-3, GRU 1e-2 (en el borde de la rejilla). En copy-48 a 2 000 pasos el SSM base fue inestable entre semillas (0,262/0,756 con lr 3e-3).
- **Memoria a largo plazo** (6 000 pasos, 5 semillas): retardo 48: TinyGPT 1,000; SSM 0,998 ± 0,003; GRU 0,837 ± 0,364. Retardo 128: TinyGPT 1,000; SSM 0,994 ± 0,004; GRU 0,461 ± 0,491. Retardo 256 no se ejecutó.
- **Ablación de inicialización temporal** (copy-48, 2 000 pasos, 5 semillas): base 0,514 ± 0,321; multiescala con atenuación 0,980 ± 0,023; sin atenuación 0,966 ± 0,024.
- **Paso 3 parcial** (3 semillas): con presupuesto igualado (3 capas, d64, 28 036 parámetros) el SSM llega a 0,978 en copy-48; la variante ampliada de 6 capas (44 912) empeora a 0,648. En charlm (1 semilla), bits por carácter sobre combinaciones nuevas: TinyGPT 1,143, SSM 1,316, GRU 1,024.
- **[INTERPRETACIÓN]** el SSM es más ligero en estado pero tiene menor recuerdo exacto a larga distancia que la atención; la sensibilidad a semilla e inicialización es alta y obliga a reportar semillas individuales.

### 3.2 Cinco tareas en secuencia, sin protección contra el olvido [MEDIDO]
Protocolo idéntico para Hyena (28 912 parámetros) y SSM multiescala (28 548): semillas 101–105, 6 000 pasos por fase, sin replay.

| Modelo | Precisión media final (5 tareas) | Media en las 4 tareas ya vistas | Retención copy-48 (fase propia → final) |
|---|---|---|---|
| Hyena | 0,279 ± 0,007 | 0,099 ± 0,009 | 1,000 → 0,084 |
| SSM multiescala | 0,400 ± 0,156 | 0,258 ± 0,199 | 1,000 → 0,422 |

Asociación: Hyena no la aprende bien en 6 000 pasos con este protocolo (0,601 ± 0,024 tras su fase; ninguna semilla llega a 90 %); el SSM multiescala sí (0,986 ± 0,028; 90 % en una mediana de 1 000 pasos). Tiempos y memoria (≈56 MB de pico) en el informe original; los tiempos son orientativos.
**[INTERPRETACIÓN]** ambos modelos sufren olvido catastrófico severo; la mayor retención del SSM tiene alta varianza (una semilla conserva 0,98 en copy-48 y otras 0,11).

### 3.3 Pila congelada: PackNet, apilado, EWC y replay [MEDIDO]
Hyena de 6 capas, 3 000 pasos por fase. Olvido medio sobre T1–T4; «n» = número de semillas.

| Configuración | n | Parámetros | Precisión media (5 tareas) | Olvido medio | Congelado verificado |
|---|---|---|---|---|---|
| Plain (6 capas) | 3 | 37 632 | 0,286 ± 0,016 | 0,789 | n/a |
| EWC λ=1 000 | 3 | 37 632 | 0,261 ± 0,022 | 0,784 | n/a |
| Replay | 3 | 37 632 | 0,888 ± 0,022 | 0,040 | n/a |
| **PackNet30** | 3 | 39 808 | **0,885 ± 0,017** | **0,000** | OK |
| PackNet50 | 1 | 39 808 | 0,813 | 0,000 | OK |
| Apilado (stack) | 3 | 39 808 | 0,723 ± 0,016 | 0,000 | OK |

Por tarea tras la quinta fase (PackNet30): copy-48 1,000; copy-128 1,000; copia-inversa 0,898; asociación 0,565; recuperación 0,962.
**[INTERPRETACIÓN]** congelar elimina el olvido sin datos antiguos, a costa de una capacidad que se agota; replay logra precisión similar pero necesita datos previos almacenados.

### 3.4 3DSC: dimensión de memoria (M1) [MEDIDO]
Se probaron cuatro formatos de almacenamiento de las cinco configuraciones PackNet (completo, diferencial, PackNet con etiquetas, disperso con pool y etiquetas de 3 bits): los cuatro reconstruyen **bit a bit** las cinco configuraciones y producen la misma precisión (media 0,885) en 3 semillas.
RAM: completo 796 160 B; diferencial/PackNet 318 464 B; disperso 174 161 B (0,22×). Cambio de configuración: completo 2,8 µs; diferencial 5,3 µs; PackNet 124 µs; disperso 193 µs.
**Corrección registrada:** una versión anterior del análisis trató 4 960 parámetros siempre activos (`alloc = −1`) como «libres», lo que invalidó cálculos de memoria; se detectó porque la prueba con el cerebro real dio precisión 0, y se corrigió en los documentos de diseño v2.
**Reserva [CALCULADO]:** el 0,22× es relativo a cinco copias completas de 39 808 parámetros; véase §3.8.

### 3.5 Abstención y enrutamiento [MEDIDO]
Banco de abstención con 3 semillas. **Iteración 1 (criterios fijados de antemano): no cumplida** (tasa de rechazo falso en conocidas A 6,3 %, B 7,7 %, D 23,2 %; calibración inviable). Se encontraron dos defectos de diseño propios: las perturbaciones de estabilidad eliminaban el marcador y dos subtipos de «estructura desconocida» eran en realidad prompts válidos de otras tareas.
**Iteración 2 (post hoc, declarada):** tasas de rechazo falso A 1,7 %, B 3,0 %, D 6,3 %. La señal de novedad estructural rechaza el 100 % de marcadores nuevos, ruido, token 0 y copy-28, pero **acepta el 91–99 % de estructuras nuevas con marcador conocido** (copy-208, asociación con 2 y 8 pares) en los métodos A y B; con el marcador perdido abstiene siempre; la señal de estabilidad aporta poco. D falló la calibración en 2 de 3 semillas.
**[INTERPRETACIÓN]** el enrutador solo detecta novedad «en el vocabulario»; no detecta tareas nuevas que reutilizan marcadores conocidos. Algunas características pueden estar filtradas por el diseño.

### 3.6 Derivación Z0 → Z1 [MEDIDO]
**Mecanismo:** Z0 se congela (hash FNV-1a 64 bits y copia en disco); Z1 es Z0 salvo un conjunto S de pesos propios más la cabeza, almacenado como lista de deltas (índice + valor, 8 B por entrada). Selección por sensibilidad (media de g² de la pérdida de la tarea nueva en Z0), contra controles azar, magnitud y anti-sensibilidad.

**Experimento A (T1 = copy-48, T2 = copy-128, semillas 101–102).** Con 910 parámetros exclusivos (366 de matriz + cabeza), el método por gradiente llegó a 1,000 en T2 en ambas semillas; el azar con 928 llegó a 0,839 y 0,908. Pero **la selección anti-sensible también alcanzó 1,000 con presupuesto grande**: las dos tareas son casi la misma función, y por eso A no discrimina bien entre criterios. Integridad: 20/20 corridas superaron las seis comprobaciones (hash de Z0 idéntico, reconstrucción bit a bit, guardado/carga).

**Experimento A2 (T2 = copia-inversa; verificado que es otra función: difieren en el 99,991 % de los ejemplos).** Con 910 exclusivos: gradiente 0,753 / 0,619; magnitud 0,310 / 0,280; azar 0,242 / 0,246; desde cero 1,000 / 0,999 (90 % entre 700 y 900 pasos). Z0 intacta (hash idéntico, T1 1,000→1,000), ocho corridas con todas las comprobaciones superadas.

**A2b: curva de presupuesto (solo gradiente).**

| Pesos de matriz K | Exclusivos | T2 s101 | T2 s102 |
|---|---|---|---|
| 334 | 910 | 0,753 | 0,619 |
| 1 000 | 1 576 | 0,884 | 0,967 |
| 3 000 | 3 576 | 1,000 | 1,000 |
| 8 000 | 8 576 | 1,000 | 1,000 |
| 34 848 | 35 424 | 1,000 | 1,000 |

El umbral para igualar a desde cero está entre 1 000 y 3 000 pesos de matriz. En velocidad a 99 % no hay ventaja clara (K=3 000: 2 300 / 1 600 pasos; desde cero 1 100 / 1 800).

**A3 (T2 = asociación, K = 1 000 y 3 000).** Gradiente 0,366 / 0,416 (K=1 000) y 0,393 / 0,448 (K=3 000); desde cero 0,609 / 0,608 (sin converger). **Resultado negativo en ambas semillas.** Ahorro de memoria de Z0+Z1 frente a dos redes: 46 % y 41 %. Z0 intacta en todas las corridas.

**[INTERPRETACIÓN]** el presupuesto de derivación necesario crece con la diferencia entre tareas (≈900 parámetros para copy-128, ≈3 600 para la inversa, más de 3 600 para asociación). T1 no se conserva en Z1 (0,08–0,40) y no se exigía.

### 3.7 Portabilidad de z [MEDIDO]
Los deltas de A3 aplicados a otras bases: sobre su Z0 reproducen exactamente; sobre una red sin entrenar (misma o distinta inicialización) o sobre la Z0 de otra semilla, la precisión cae a 0,02–0,16 (azar). La red completa guardada como configuración densa da el mismo resultado (0,609 / 0,608) en las cuatro bases, bit a bit tras aplicarla.
**[INTERPRETACIÓN]** portabilidad y ahorro por compartición se excluyen en el diseño actual: un z completo es portable pero cuesta lo mismo que una red; un z diferencial ahorra pero depende de su base. Que exista un delta transferible entre bases es una **[HIPÓTESIS]** sin probar.

### 3.8 Línea base de red mínima por tarea (P1) [MEDIDO]
Cada tarea entrenada sola, 3 000 pasos, 5 tamaños, 2 semillas. Red mínima (≥0,95 en ambas semillas): copy-48 y copy-128 con 1 608 parámetros; copia-inversa y recuperación con 5 008; asociación **ninguna con Hyena** (máximo 0,59–0,61 con 13 248 o 37 632; el SSM no se probó en P1).

| Esquema | Parámetros | Bytes | Calidad |
|---|---|---|---|
| Cinco redes de 39 808 (referencia usada hasta entonces) | 199 040 | 796 160 | — |
| Cuatro redes mínimas | 13 232 | 52 928 | ≈1,0 en las 4 |
| Cuatro mínimas + asociación (red de 9 488) | 22 720 | 90 880 | asociación ≈0,57 |
| PackNet30 (una red) | 39 808 | 159 232 (174 160 con etiquetas) | 0,885 de media |

**[INTERPRETACIÓN]** frente a esta línea base, PackNet30 ocupa entre 1,75 y 3 veces más memoria y rinde peor en copia-inversa (0,898) y recuperación (0,962). Los ahorros anteriores eran relativos a una referencia inflada.

### 3.9 PackNet en redes compartidas pequeñas (P2, P3) [MEDIDO]
**P2:** tres redes (10 576, 15 056, 21 520 parámetros) más la referencia de 39 808; poda por magnitud y por gradiente (Taylor de primer orden); asociación al final; keep 0,3. Criterio fijado: ≥0,95 en las 4 tareas resolubles en ambas semillas.

| Red | Copia-inversa (s101 / s102) | Recuperación (s101 / s102) | Bytes | ¿Viable? |
|---|---|---|---|---|
| 10 576 magnitud | 0,701 / 0,657 | 0,881 / 0,614 | 46 270 | no |
| 15 056 magnitud | 0,622 / 0,414 | 0,870 / 0,703 | 65 870 | no |
| 21 520 magnitud | 0,873 / 0,934 | 0,935 / 0,796 | 94 150 | no |
| 39 808 magnitud (ref.) | 0,999 / 0,957 | 0,989 / 0,884 | 174 160 | no |

La poda por gradiente no superó a la de magnitud por la regla fijada (solo ganó en ambas semillas en 1 de 3 tamaños). Congelado verificado en las 14 corridas.
**P3** (red de 21 520 con cupos por necesidad 1 608 / 1 608 / 5 008 / 5 008): copy-48 0,746 / 0,366 (roto por podar al 9 %), copy-128 1,000 / 0,987, copia-inversa 0,981 / 0,933, recuperación 1,000 / 1,000, asociación 0,515 / 0,529. **No viable** por copy-48.
**[INTERPRETACIÓN]** el cuello de botella es la capacidad asignada a cada tarea y no solo el tamaño; la copia inversa solo converge con ≈5 000 pesos propios (en la red de 39 808 recibe 5 122). Una fracción mayor para la primera tarea queda sin probar [HIPÓTESIS].

### 3.10 Gaming (ViZDoom + PPO) [MEDIDO, parcial]
Herramienta Python con contrato de intercambio (protocolo 0.1), conectores mock y ViZDoom, cerebro PPO-CNN y telemetría privilegiada separada. En v0.1 se verificaron compilación, 3 pruebas y entrenamiento/guardado de PPO con el conector mock; ViZDoom y la integración con Aithernite no se habían ejecutado en el entorno de construcción.
Sesión de entrenamiento real del usuario (Windows, ViZDoom): **30 episodios, 1 417 pasos, recompensa media −191,5 por episodio, una sola semilla (12 345)**; evaluaciones de un episodio con el modelo y con una política aleatoria (recompensas de −370, −385 y +45 en episodios únicos). **Con estos datos no se puede afirmar aprendizaje ni compararlo con la política aleatoria** (n = 1 por evaluación).
La v0.2 (piloto A/B/C: 5 semillas de pesos, 300 episodios por ejecución, evaluación con 100 episodios, Wilson, McNemar exacto, bootstrap por clústeres) está implementada y **no se ha ejecutado de extremo a extremo**; sus pruebas con torch deben correrse primero.

---

## 4. Síntesis de hipótesis

| Hipótesis | Estado | Evidencia |
|---|---|---|
| El entrenamiento secuencial ingenuo olvida | Respaldada | §3.2 |
| Congelar por tarea elimina el olvido | Respaldada (con capacidad finita) | §3.3 |
| Una configuración derivada preserva la base y reconstruye exacta | Respaldada | §3.6, integridad 100 % |
| Una derivación con ≈900 parámetros aprende una tarea distinta | **No respaldada** (sí con tareas casi idénticas) | A, A2 |
| Con ≈3 600 parámetros se iguala a entrenar desde cero (copia inversa) | Respaldada con 2 semillas | A2b |
| La derivación aprende asociación con ≤3 576 parámetros | **No respaldada** | A3 |
| El delta de z es portable a redes sin entrenar | **Refutada** | §3.7 |
| PackNet/3DSC reducen memoria frente a redes del tamaño adecuado | **No respaldada** | P1, P2 |
| PackNet pequeño con reparto fijo es viable (4 tareas ≥0,95) | **No respaldada** | P2 |
| Reparto por necesidad cierra la brecha | Parcial; rompe la primera tarea | P3 |
| Un enrutador de abstención cubre tareas nuevas | **No respaldada** (sí marcadores nuevos) | §3.5 |
| Más capacidad o mejor entrenamiento resuelve la asociación en Hyena | Sin respuesta (ningún tamaño ni 6 000 pasos); el SSM sí la aprende | §3.2, P1 |

---

## 5. Errores propios y correcciones

1. **Contabilidad de memoria con `alloc = −1`:** 4 960 parámetros siempre activos se trataron como libres; corregido en diseño v2 y en la prueba M1.
2. **Abstención, iteración 1:** perturbaciones que eliminaban el marcador y subtipos de novedad que eran prompts válidos; el análisis posterior es post hoc y está etiquetado.
3. **Línea base inflada de memoria:** todos los ahorros de M1, A y A3 se calcularon contra redes completas; P1 lo corrige. Los porcentajes originales se conservan en los informes con su advertencia.
4. **Criterio de «red mínima» de P1:** se fijó con las corridas en marcha, después de ver los tamaños A y B; no se ajustó por semilla.
5. **Reproducibilidad exacta:** la Z0 reentrenada con el binario actual es determinista dentro del binario pero no idéntica bit a bit a corridas anteriores; para A2 en adelante se reutilizó la Z0 de A (hash registrado).

---

## 6. Amenazas a la validez y limitaciones

- **Escala:** modelos de 1 608 a 39 808 parámetros y tareas sintéticas de vocabulario 16; sin garantías sobre modelos mayores o datos reales.
- **Muestra:** 2–5 semillas por condición; la mayoría de las comparaciones de 3DSC usan 2; sin intervalos de confianza salvo donde se indica Wilson.
- **Entrenamiento:** 3 000 pasos por fase (6 000 en la etapa de cinco tareas); sin búsqueda de hiperparámetros salvo el barrido de lr de la etapa SSM. La asociación no converge en Hyena en ningún protocolo probado, por lo que las comparaciones sobre ella (A3, P1–P3) son contra un techo bajo; el SSM sí la aprende, y los experimentos de derivación, PackNet y red mínima **no se repitieron con el SSM**.
- **Evaluación:** 200 secuencias por precisión final y 64 por sonda de curva; los umbrales de pasos son aproximados.
- **Tiempos:** medidos con dos procesos en paralelo y varianza alta; no son un benchmark controlado.
- **Diseño:** tamaños que mezclan anchura y profundidad (P2); cupos de P3 tomados de P1 sin optimizar; Taylor de primer orden como único criterio de poda alternativo.
- **Gaming:** una semilla, una sola sesión de entrenamiento, sin evaluación comparable.
- **Autoría de la ejecución:** gran parte de los experimentos fue ejecutada y analizada por un asistente de IA; el código y los datos crudos se publican para su verificación independiente.

---

## 7. Reproducibilidad

- **Compilación y pruebas:** `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DDRHEN_BUILD_VISUALIZER=OFF && cmake --build build -j2 && ctest --test-dir build` (C++20, GCC 13.3 verificado; MSVC no certificado).
- **Experimentos:** ejecutables en `build/experimentos/`; cada informe incluye la línea de órdenes, semillas, salidas CSV y registros. Los modelos PackNet30 (semillas 101–103) y las Z0 de las semillas 101 y 102 se incluyen con sus hashes.
- **Verificación de integridad del paquete:** `MANIFEST_SHA256.txt`.
- **Pruebas de humo** (100 pasos) de los 14 programas de experimentos pasan; no sustituyen las corridas completas.

---

## 8. Decisiones pendientes

1. Resolver la asociación en Hyena como problema aislado (más pasos, otro lr, orden 3 o bloque MLP) o repetir P1–P3 con el SSM, que sí la aprende, antes de comparar mecanismos de compartición.
2. Si el objetivo es ligereza en el equipo del usuario, medir la huella (bytes, RAM por contexto, tokens/s en CPU) de TinyGPT, GRU, SSM y Hyena con el mismo número de parámetros; esa medición no se ha hecho.
3. Decidir si 3DSC continúa como línea de investigación sobre un banco de tareas mayor y con familias relacionadas.

---

## 9. Contenido del paquete de publicación

| Archivo | Contenido |
|---|---|
| `Aithernite_1_documento.zip` | este informe, manifiesto SHA-256, avisos de licencias |
| `Aithernite_2_laboratorio.zip` | laboratorio DRHEN consolidado (código, pruebas, documentación, experimentos como programas) |
| `Aithernite_3_experimentos_y_datos.zip` | informes, diseños, datos crudos por semilla, registros y modelos de las líneas SSM, Hyena, pila congelada y 3DSC |
| `Aithernite_4_gaming.zip` | herramienta Gaming v0.2, evidencia de v0.1 (sesión de 30 episodios, punto de control, registros) |

**Licencias:** el proyecto no tiene una licencia asignada; el laboratorio incluye bibliotecas de terceros (SFML 3.1.0, imgui-SFML, Dear ImGui) con sus propias licencias. El autor debe elegir la licencia del código propio antes de la publicación (véase `LICENCIAS_Y_AVISOS.md`).
