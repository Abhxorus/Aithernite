# Plan de diseño: agente local que mejora con supervisión, memoria y expertos pequeños

Estado: **diseño, sin implementar**. Este documento recoge lo discutido y fija qué se va a medir, en qué
orden y con qué criterios. No hay código nuevo asociado; el núcleo de DRHEN y el laboratorio no cambian.

## 1. Objetivo y principios

Objetivo: una IA local, útil en tareas acotadas (primero, programar páginas web pequeñas), que pueda
mejorar con prueba y error bajo supervisión humana, sin depender de una GPU de gama alta y sin poner en
riesgo el equipo.

Principios (decididos por el usuario salvo indicación):

1. **El cerebro principal no se modifica** por defecto. Lo que cambia son módulos separados.
2. **Todo cambio es versionado y reversible**: copia por sesión de mejora, registro de qué datos se
   usaron y vuelta atrás posible.
3. **Evaluación fija y pareada**: las mismas tareas y semillas antes y después, como en el laboratorio.
   Una mejora que no se mide no cuenta.
4. **Supervisión humana**: todo código generado se revisa; las herramientas del agente son limitadas.
5. **Informar con honestidad**: se documentan también los resultados negativos.
6. **Un mecanismo a la vez**, como en los pasos 1 a 7 del laboratorio.

## 2. Hardware conocido y restricciones

- Portátil con Nvidia 4060 (8 GB de VRAM) y PC de escritorio con Nvidia 5060 (8 GB de VRAM en la versión
  normal; la 5060 Ti existe con 8 o 16 GB, **pendiente confirmar el modelo exacto**). Windows nativo.
- **Pendiente:** cantidad de RAM del equipo de escritorio. Decide si un modelo de expertos (MoE) con los
  expertos en memoria del sistema es viable (para un 30B-A3B en Q4 se citan unos 18–20 GB solo de pesos).
- Con 8 GB de VRAM: modelos densos de 3–4B cómodos, 7–8B cuantizados justos, QLoRA cómodo en 1–4B.
- El entorno de trabajo de Claude no tiene GPU ni acceso a Hugging Face: todo lo que use CUDA o descargue
  modelos lo ejecuta el usuario en su equipo. Lo que se pueda simular (agente simulado, lógica de
  evaluación, laboratorio C++) se prueba aquí.

## 3. Arquitectura propuesta (por componentes)

```
 tareas fijas ──► agente (arnés) ──► modelo base (congelado)
                     │  ▲                 ▲
                     │  └── memoria externa (notas/RAG) ──┐
                     │  └── especialistas pequeños (herramientas)
                     ▼
            registro de trazas ──► evaluador ──► decisión humana
                                         │
                                  (más adelante)
                                  sesión de mejora: adaptador versionado
```

| Componente | Qué es | Cambia con datos | Riesgo de olvido | Prioridad |
|---|---|---|---|---|
| Modelo base | Modelo abierto cuantizado, ejecutado con llama.cpp/Ollama | No | Ninguno | Ya existe |
| Arnés del agente | Bucle generar → ejecutar → leer error → reintentar, en contenedor sin internet y con carpeta única | No | — | 1 |
| Registro de trazas | Cada intento con prompt, código, resultado de pruebas y nota (formato estructurado) | Se acumula | — | 1 |
| Evaluador | Tareas web pequeñas con pruebas automáticas, con partición entrenamiento/reservada | No | — | 1 |
| Memoria externa | Notas y lecciones verificadas, consultables (recuperación) | Sí, sin entrenar | Ninguno | 2 |
| Especialistas pequeños | Modelos diminutos como herramientas (clasificar errores, predecir, ordenar) | Sí, por separado | Aislado por módulo | 4 |
| Adaptadores (LoRA) | Pesos pequeños por habilidad, con el base congelado | Sí, por sesión | Medir con retención | 5 |
| Enrutador | Decide qué módulo consultar; al principio, reglas o elección manual | — | — | Con cada módulo |

Notas de diseño:

- La **memoria externa es el sitio natural del conocimiento factual**: es exacta, editable, auditable y
  sin olvido. Una red pequeña memoriza hechos de forma poco fiable (esto se verifica en el experimento 6.2,
  no se da por hecho).
- Los **especialistas** sirven para patrones y habilidades, no para datos exactos.
- El agente, ya sea un arnés propio u otro (OpenClaw endurecido, OpenHands), se evalúa **con las mismas
  tareas y trazas**, de modo que la elección sea medible y no una cuestión de comodidad (sección 5).

## 4. Entorno de ejecución y seguridad del agente

Aislamiento deseado (aplica a cualquier agente que se pruebe):

- Contenedor Docker en Windows (WSL2), **sin internet**; solo alcanza el servidor de modelos local.
- Una única carpeta de trabajo montada; el agente no ve el resto del disco.
- Herramientas permitidas: escribir en la carpeta, ejecutar las pruebas del proyecto, leer y escribir notas.
  Sin instalar paquetes ni ejecutar comandos libres.
- Todo lo generado queda en cuarentena; el usuario revisa un diff por tarea antes de usarlo fuera.
- Límites de tiempo, memoria y CPU por ejecución.

Consideraciones sobre agentes existentes (consultadas en la web en noviembre de 2026; verificar antes de
usarlos):

- **OpenClaw** tiene una aplicación de escritorio para Windows (Windows Hub) que puede configurar el
  Gateway dentro de una distro de WSL propia, y un panel web local. Su modo de nodo de Windows da
  capacidades sobre el equipo y debería quedar **apagado**. Hay avisos de seguridad acumulados y su
  documentación desaconseja modelos pequeños para agentes con herramientas.
- **OpenHands** ejecuta los comandos dentro de un contenedor sandbox y ofrece interfaz web; su registro de
  eventos completo puede servir de fuente de trazas. Las guías indican que la calidad de los modelos locales
  mejora de forma notable desde unos 32B, que no caben en 8 GB de VRAM.
- Un **arnés propio mínimo** tiene la superficie más pequeña y el formato de trazas que necesitamos.

## 5. Fases, métricas y criterios de salida

Cada fase termina con una decisión explícita, y no se pasa a la siguiente sin cumplirla.

**Fase 0: línea base de hardware.** Medir en el equipo del usuario tokens por segundo, memoria y latencia de
uno o dos modelos densos (3–4B y 7–8B cuantizados) y, si la RAM lo permite, un MoE con expertos en CPU
(`--n-cpu-moe` o `--fit` en llama.cpp). Salida: tabla de velocidad y memoria por modelo.

**Fase 1: agente y evaluación sin aprendizaje.** Arnés (o agente existente) con bucle de reintentos y notas
en archivo; conjunto fijo de tareas web pequeñas con pruebas automáticas. Métrica: tasa de éxito por tarea,
intentos hasta el éxito, tiempo. Salida: **tasa de éxito inicial**. Si es muy baja (orientativo: menos del
10 %), casi no habrá éxitos que aprovechar y hay que subir de modelo o bajar la dificultad de las tareas.

**Fase 2: memoria externa.** Añadir notas verificadas consultables. Medir con y sin memoria en las mismas
tareas (ablación), y la precisión de lo recuperado. Salida: mejora medida o conclusión de que no ayuda.

**Fase 3: retención en el laboratorio** (sección 6.1). Puede ejecutarse en paralelo a las fases 1 y 2 porque
solo usa el laboratorio C++.

**Fase 4: especialista pequeño**, solo si la fase 2 deja un hueco medido que no es de hechos.

**Fase 5: sesión de mejora con adaptador (QLoRA).** Requiere GPU y se ejecuta en el equipo del usuario.
Condiciones: éxitos filtrados por pruebas, datos de entrenamiento y evaluación separados, adaptador
versionado, evaluación de retención sobre tareas anteriores y conjunto de capacidades generales. Se acepta
solo si mejora la tarea objetivo sin caer en retención más de un umbral fijado de antemano. Entrenar siempre
desde el base con los éxitos acumulados (no encadenar sesiones) mientras no se demuestre lo contrario.

Riesgos conocidos y mitigaciones:

| Riesgo | Mitigación |
|---|---|
| Reforzar sus propios errores al aprender de datos generados por él | Filtrar por éxito verificable; mezclar datos externos buenos; revisar una muestra a mano |
| Trampas en la recompensa (pasar pruebas triviales) | Pruebas bien diseñadas; revisión humana; tareas reservadas |
| Sobreajuste a las tareas de evaluación | Partición entrenamiento/reservada que nunca se mezcla |
| Memoria llena de ruido | Solo notas verificadas, sin duplicados, con caducidad y revisión |
| Inyección vía contenido externo | Sandbox sin internet y memoria sin ingestión de web |
| Contexto que ocupa VRAM | Contexto moderado; caché KV cuantizada; medir en Fase 0 |

## 6. Experimentos del laboratorio

Ambos usan el mismo método que los pasos anteriores: semillas emparejadas, evaluación congelada sobre
clones, informes CSV/Markdown reproducibles, y todos los resultados negativos documentados.

### 6.1 Retención: aprender A, luego B (estabilidad-plasticidad)

Pregunta: ¿una red que aprende A y luego B conserva A, y puede el crecimiento de estructura nueva, con lo
viejo protegido, conservar más que las alternativas simples?

Protocolo: Fase 1: entrenar A hasta un criterio fijo y medir A. Fase 2: entrenar B y medir A y B.
Fase 3 (opcional): tarea C. Tareas candidatas con la misma interfaz de decisión binaria: `xor_and`,
`temporal_order`, `temporal_interval` (confirmar contra el catálogo actual). Al menos 10 semillas por
condición.

| Brazo | Descripción | Función |
|---|---|---|
| 1. Plástica libre | STDP y dopamina activos, sin protección | Medir el olvido |
| 2. Estabilizada | `stab_all` | ¿Basta estabilizar? |
| 3. Congelada con lectura nueva | Tras A se congela la red y solo se reentrena la lectura para B | **Rival a batir** (equivale a congelar el base y añadir un módulo) |
| 4. Crecimiento protegido | Tras A, lo existente queda protegido; solo la estructura nueva aprende B | La idea de estructura que crece |
| 5. Control no espiking | MLP con aprendizaje normal, con memoria de repaso, y con módulo nuevo sobre lo congelado | Equivalente a ajuste fino y adaptadores |

Decisiones de diseño:

- **Disparo del crecimiento por cambio de tarea marcado por el humano**, con presupuesto fijo de neuronas
  y sinapsis. En la prueba de autorregulación de tamaño la puerta G no autorizó crecimiento en ninguna de
  las 15 corridas; dejarla decidir podría medir una red que nunca crece. Detectar el cambio de tarea
  automáticamente queda para una segunda fase.
- Lectura **compartida sin indicar la tarea** (donde aparece la interferencia) y variante con una cabeza de
  lectura por tarea (cota superior de estabilidad).
- Las neuronas nuevas empiezan con peso cero (comportamiento actual del núcleo).

Métricas: matriz de precisión (A y B tras cada fase), olvido (A tras A menos A tras B), neuronas y sinapsis
añadidas, operaciones y tiempo.

Criterio de decisión (umbrales de partida, discutibles, fijados antes de ver resultados): el crecimiento
se considera útil solo si mejora la retención frente al brazo 3 con intervalo de confianza que excluya cero
(orientativo: 5 puntos o más) y B no baja más de 2 puntos.

Interpretación:

- Gana el brazo 3: respalda el diseño simple de base congelado más módulo por habilidad.
- Gana el brazo 4: hay una razón para investigar estructuras que crecen, sin que esté probado a escala de
  lenguaje.
- Todo olvida por igual: la estabilidad exige mecanismos explícitos (repaso, protección).

### 6.2 Capacidad y olvido al almacenar hechos

Pregunta: ¿cuánto conocimiento factual puede guardar de forma fiable un experto neuronal que se enriquece
con datos, comparado con una memoria exacta?

Tarea propuesta (a definir con detalle antes de implementar): asociaciones clave → valor (por ejemplo,
64 claves con 8 valores posibles), presentadas por lotes. Tras cada lote nuevo se mide el acierto sobre
**todos** los hechos vistos hasta ese momento.

Brazos: (a) tabla exacta (control: debe ser perfecta); (b) MLP entrenado de forma incremental; (c) SNN con
lectura entrenada; (d) SNN con crecimiento protegido (si el 6.1 lo justifica).

Métricas: acierto sobre hechos antiguos y nuevos por lote, hechos recordados frente a hechos presentados,
operaciones y memoria por consulta.

Qué decide: si las redes pequeñas se quedan por debajo de la tabla exacta o interfieren al añadir hechos
(hipótesis a refutar, no dada por cierta), se confirma que el conocimiento factual debe vivir en memoria
externa y los expertos neuronales se reservan para patrones.

Cómo se reutiliza fuera del laboratorio: la matriz de retención y la evaluación por lotes se aplican igual a
la memoria externa y a los adaptadores del modelo abierto.

## 7. Orden de trabajo propuesto

1. Confirmar RAM y modelo exacto de la GPU de escritorio (decide Fase 0 y viabilidad de MoE).
2. Fijar el conjunto de tareas web y el formato de trazas (Fase 1).
3. Diseñar al detalle el experimento 6.1 y, cuando se apruebe, implementarlo en el laboratorio.
4. Fase 2 en cuanto haya tasa de éxito inicial.
5. 6.2 después de 6.1.

## 8. Decisiones abiertas

- Qué agente probar primero (arnés propio, OpenClaw endurecido, OpenHands) o si se comparan los tres con las
  mismas tareas.
- Qué tareas web forman el conjunto fijo y cómo se dividen entre entrenamiento y reservadas.
- Qué tareas y cuántas semillas para 6.1.
- Si se activa el crecimiento automático (puerta G) o solo el disparado por el humano.
- Umbrales finales de aceptación para la Fase 5.

## 9. Qué no se sabe

- No hay evidencia de que el crecimiento estructural de una SNN ayude a aprender o retener a escala de
  lenguaje; en nuestras pruebas la puerta de crecimiento casi nunca se abrió.
- No se midió el rendimiento real de ningún agente con modelos locales en el hardware del usuario.
- Las velocidades de modelos MoE con expertos en CPU provienen de informes de usuarios, no de nuestras
  mediciones.

## 10. Referencias consultadas (noviembre de 2026)

- OpenClaw en Windows: https://docs.openclaw.ai/platforms/windows
- Aislamiento de OpenClaw con OpenShell (NVIDIA): https://build.nvidia.com/playbooks/openshell/overview
- OpenHands con Ollama (tutorial): https://www.datacamp.com/tutorial/openhands
- MoE con expertos en CPU en llama.cpp: https://llmhardware.io/guides/moe-hybrid-gpu-cpu-offloading-guide
- MoE en CPU, rendimiento: https://inventivehq.com/blog/moe-on-cpu-benchmark
- Especificaciones de la RTX 5060: https://flopper.io/gpu/nvidia-geforce-rtx-5060-8gb

## 11. Actualización v8.0 (decisiones y estado)

Las ideas de las secciones anteriores quedaron **implementadas** en `agent_lab/` (ver `docs/agent_lab.md`):

- Se incorporan los seis ajustes del contraste con la literatura: (1) la memoria externa es la línea base fuerte
  (el RAG supera al ajuste fino para inyectar conocimiento); (2) no se toca el modelo grande; (3) sin entrenar con
  resúmenes propios; (4) repetición desde apuntes como base de retención; (5) evaluación escalonada (humo → rápido → medio);
  (6) control placebo y diseño pareado.
- Bucle de consolidación: apuntes verificados → expertos (sueño) → auditoría contra los apuntes → refuerzo/crecimiento → contraste.
- Experimento factorial C0–C4 con horizontes corto/medio/largo (sondeos en distintos ciclos) y edad de la regla.
- La sección 5 (fases) pasa a: Fase 0 y 1 hechas con un arnés propio (no OpenClaw); Fase 2 = validación con modelo real.
- Los expertos de esta versión son n-gramas con hash en CPU. Un experto neuronal con crecimiento queda para después.
