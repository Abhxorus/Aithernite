# Laboratorio de agente con memoria (D.R.H.E.N. fase 2)

Una pequeña «caja agéntica» que aloja un modelo abierto local y mide si una **memoria externa** —apuntes y expertos pequeños en CPU— mejora su trabajo **sin tocar los pesos del modelo grande**. Sustituye a las SNN como línea activa (las SNN quedan congeladas, ver `docs/snn_lab_archivo.md`).

Solo biblioteca estándar de Python (≥ 3.9). Instrucciones paso a paso: **`INSTRUCCIONES_WINDOWS.md`**.

## Idea en una página

```
tarea ──► AGENTE (modelo grande en GPU) ──► escribe solution.py ──► SANDBOX (Docker) ──► pruebas
              ▲   ▲                                                         │ mensajes de fallo
   contexto   │   └─ buscar_notas / consultar_experto (opcional)            ▼
   inicial    │                                                    libreta de APUNTES (JSONL, fuente de verdad)
              │                                                             │ al terminar un ciclo de tareas
      MEMORIA ◄──────────── SUEÑO (modelo grande parado, solo CPU) ◄─────────┘
   apuntes + expertos        consolida apuntes verificados → expertos, audita, crece, contrasta
```

- **Libreta de apuntes**: cada fallo de prueba que acaba en éxito deja un apunte verificado con procedencia. Búsqueda BM25. No se borra solo; olvidar es explícito y con simulación previa.
- **Libreta de tareas**: estado de cada tarea (pendiente, en curso, hecha, fallida).
- **Expertos**: fragmentos de memoria asociativa de n-gramas con hash, uno por dominio (más uno «general» para reglas vistas en ≥ 2 dominios). Corren en CPU. Capacidad limitada a propósito: al llenarse se **congelan** y se crea otro (crecimiento). Sirven para **recordar**, no para aprender: el modelo grande no se entrena.
- **Sueño**: tras cada ciclo, con el modelo grande ocioso: consolida apuntes verificados nuevos, **audita** la fidelidad del experto contra *todos* los apuntes verificados (los apuntes mandan), refuerza si baja de 85 % y registra el coste en CPU.
- **Contraste (C3)**: si un experto y un apunte verificado más reciente discrepan sobre una regla, se descarta la pista del experto (memoria obsoleta tras la deriva del mundo).

## El mundo de pruebas: «Zafiro»

Un sistema de diseño **inventado** con 13 reglas no documentadas (prefijo `zf-` en clases, escape de HTML, formato de moneda y fechas en español, estados vacíos…). El modelo no puede conocerlas de antemano: solo las descubre por los mensajes de fallo de las pruebas. Así la memoria *es necesaria* y no se confunde con conocimiento previo.

- 30 tareas de flujo (10 plantillas × 3 instancias, barajadas), 10 de sondeo «visto» y 4 de **transferencia** (plantillas `menu` y `producto`, nunca vistas en el flujo).
- Tras `deriva_ciclo` el mundo cambia (reglas R5 y R7 distintas) para medir memoria obsoleta.
- Las 44 tareas se verifican con una solución de referencia en ambos mundos y cada regla se comprueba apagándola (`python -m drhen_agent tareas`).

## Condiciones (diseño factorial)

| | Apuntes mostrados | Expertos mostrados | Notas |
|---|---|---|---|
| C0 | no | no | sin memoria |
| C1 | sí | no | sin contraste: puede traer apuntes viejos y nuevos a la vez |
| C2 | no | sí | consolidados en el sueño desde apuntes verificados |
| C3 | sí | sí | con contraste (los apuntes verificados recientes ganan) |
| C4 | no | sí, **placebo** | pistas barajadas entre sí: control de «parece memoria» |

Mismas tareas y semillas en todas las condiciones (diseño **pareado**). Se miden **corto/medio/largo plazo** con sondeos en distintos ciclos (sin aprendizaje durante el sondeo) y la **edad** de lo que había que recordar.

## Informe

`resultados/<fecha>/informe.md` (+ `informe.json`, `filas.csv`, `suenos.jsonl`, `entorno.json`, `revision.md`, `transcripciones/`):
1. Entorno (modelo, GPU, sandbox, diseño) · 2. **Diagnóstico automático** de problemas (formato, tiempos, techo/suelo, velocidad, denegaciones, excepciones) · 3. Flujo con diferencias pareadas e IC 95 % por bootstrap · 4. Memoria sobre tareas vistas por horizonte · 5. Transferencia · 6. Acierto por edad de la regla · 7. Coste y salud del sueño (CPU, fidelidad, congelaciones) · 8. Tipos de fallo y reglas que quedan sin cumplir · 9. Lectura honesta.

## Órdenes

`doctor · selftest · tareas · plan · run (--preset humo|rapido|medio|completo) · informe · empaquetar`

## Estructura

```
drhen_agent/  tasks.py (Zafiro) · data/ (comprobador y referencia) · agent.py · tools/política en agent.py
              sandbox.py · llm.py (+MockLLM) · notes.py · experts.py · memory.py · runner.py · report.py · cli.py
config/       perfiles JSON (laptop_4060_seguro, _mayor, _extremo, escritorio_5060, simulado)
tests/        test_lab.py (29 pruebas)
ejemplo_informe_simulado/   informe de ejemplo generado con el modelo FALSO
```

## Qué se verificó y qué no

Verificado en el entorno de desarrollo (Linux, Python 3.13): 29 pruebas unitarias, autoprueba, las 44 tareas con su referencia, el cliente HTTP contra un servidor falso tipo Ollama (incluye `<think>` y errores de conexión), política de herramientas, revisión estática, reanudación, informe y paquete.

**No verificado**: ejecución con un modelo real; el sandbox con un daemon de Docker real (solo se probaron los argumentos generados); Windows nativo; la velocidad en tu GPU. Por eso existen `doctor` y la prueba de humo: lo que falle ahí es lo siguiente que se arregla.

## Límites conocidos (no se esconden)

- El MockLLM no puede simular memoria confusa u obsoleta ni juzgar el placebo: su informe solo prueba que la tubería funciona.
- Zafiro es un mundo pequeño y sintético; un buen resultado no se generaliza a programación real.
- Un fallo ya revela la regla en su mensaje: por eso la métrica principal es el **primer intento**.
- Los expertos son n-gramas con hash, no redes neuronales. Responden a «¿puede una memoria pequeña en CPU recuperar lo consolidado y cuánto cuesta?»; no a si una red que crece aprende mejor. Eso queda como fase posterior.
