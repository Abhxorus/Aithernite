# Laboratorio de agente — decisiones de diseño (v8.0)

Este documento resume por qué el laboratorio es como es. La guía de uso está en `agent_lab/README_ES.md` y `agent_lab/INSTRUCCIONES_WINDOWS.md`; el plan de investigación original, en `docs/plan_agente_expertos.md`.

## Decisiones tomadas

| Tema | Decisión | Motivo |
|---|---|---|
| Línea activa | Agente local con memoria externa; SNN congeladas | Las SNN no resultaron más baratas en CPU ni mostraron escalado a lenguaje (ver `docs/snn_lab_archivo.md`) |
| Modelo grande | Servidor externo (Ollama/llama.cpp, API tipo OpenAI en 127.0.0.1); **nunca se entrena** | Evita olvido catastrófico; cualquier modelo abierto se puede cambiar por configuración |
| GPU/CPU | Modelo grande en GPU; memoria en CPU; sueño **secuencial** | Pedido explícito: dormir al terminar, no en paralelo (coste); deja la VRAM al modelo |
| Memoria | Apuntes (fuente de verdad, nunca se sobrescriben) + expertos (derivados, reconstruibles) | Reproduce la práctica de repetición desde apuntes, la base de continual learning más fuerte |
| Entrenar con resúmenes del propio modelo | **No** | Riesgo de colapso por datos autogenerados; los expertos solo ven apuntes verificados por pruebas |
| Verificación | Un apunte solo alimenta a los expertos si la tarea acabó pasando las pruebas | Evita consolidar errores |
| Contraste | Los apuntes verificados recientes ganan a los expertos | Tratamiento de memoria obsoleta tras cambios de reglas |
| Crecimiento | Fragmentos congelados al llenarse + nuevo fragmento; refuerzo si la fidelidad < 85 % | Versión mínima y medible de «crear neuronas/sinapsis cuando baja el rendimiento» |
| Control | C4 expertos placebo | Separa «ayuda el contenido» de «ayuda tener contexto extra» |
| Estadística | Diseño pareado, bootstrap 95 %, «sin diferencia demostrable» cuando el IC cruza 0 | Con pocas tareas, no declarar efectos que no existen |
| Seguridad | Política de herramientas (lo denegado gana) → revisión estática → Docker sin red | Ideas tomadas de la separación política/sandbox de OpenClaw, sin usar su código ni su superficie |

## Qué se tomó (y qué no) de OpenClaw

Se leyó la documentación y fuentes del adjunto **sin ejecutar nada**. Se adoptaron ideas: política de herramientas con denegación prioritaria, procedencia de la memoria, prevención de bucles de recuerdo (apuntes duplicados se descartan), olvido con simulación previa, comprobación de entorno antes de operar. **No** se usó su código: es una aplicación de asistente multicanal con gran superficie de ataque, difícil de auditar para este experimento.

## Pendiente / siguiente

1. Validar con un modelo real (prueba de humo) y corregir lo que falle.
2. Elegir tamaño de muestra según la varianza observada (semillas y tareas).
3. Si la memoria externa aporta, comparar el experto de n-gramas con un experto neuronal pequeño en CPU (y solo entonces retomar crecimiento neuronal).
4. Verificar el sandbox con Docker real y la versión de Windows.
5. Pendientes heredados de las SNN: verificación con MSVC (`docs/snn_lab_archivo.md`).
