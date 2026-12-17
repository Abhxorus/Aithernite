# Agent Lab con un modelo real — primeras pruebas (v8.8)

Hardware: portátil RTX 4060 Laptop 8 GB, 15,7 GB de RAM, Windows 11, Python 3.12. Modelo: `qwen2.5:7b` en Ollama
(100 % en GPU, ≈ 46 tokens/s, contexto ampliado a 8192). Sin Docker: modo local con revisión estática previa.
Resultados: `reports/agent_lab_real/20261126_rapido_3semillas_qwen25_7b/`.

## Fallos del laboratorio encontrados al probarlo de verdad (todos corregidos)

| Síntoma | Causa | Corrección |
|---|---|---|
| Error al guardar la configuración en Windows | Archivos abiertos sin `encoding="utf-8"` (Windows usa cp1252) | Codificación explícita en todo el código; probado con codificación ASCII |
| Velocidad medida de 1,1 tok/s | La medida incluía la carga inicial del modelo | El diagnóstico calienta el modelo antes de medir |
| Casi todo fallaba por «formato» | El analizador exigía un formato rígido; qwen olvidaba cerrar el bloque o ponía `FIN_ACCION` antes del código | Analizador tolerante (busca el código en toda la respuesta) y ejemplo de respuesta correcta en las instrucciones; validado con las 57 respuestas reales |
| `menu` imposible de resolver | El enunciado no decía el formato de los datos de entrada | Cada enunciado incluye un ejemplo de llamada |
| Fallo sin pista con lista vacía | El mensaje no decía la entrada ni la regla R10 | Los mensajes incluyen la entrada; salida vacía con lista vacía se reporta como R10 |
| La memoria entregaba la misma regla 3 veces | Recuperación sin eliminar duplicados | Sin reglas repetidas y con prioridad al mismo componente; validado con la memoria real |
| El diagnóstico culpaba a imports prohibidos | Mensaje genérico | Distingue errores de sintaxis del modelo (fueron el 100 %) |
| Comparaciones siempre en 0 | El modelo nunca acierta al primer intento | El informe compara también éxito final e intentos |
| Fidelidad de los expertos ≈ 48 % | **Diseño:** la consulta de un experto es igual para todas las reglas de un componente; solo devuelve 3 de 4–5 reglas | Pendiente (ver más abajo) |

## Resultado: experimento rápido, 3 semillas (48 tareas por condición)

| | C0 sin memoria | C1 solo apuntes | C3 apuntes + expertos |
|---|---|---|---|
| Éxito en el flujo de aprendizaje (30 tareas) | 40 % | **67 %** | 57 % |
| Éxito por semilla (flujo) | 3 / 4 / 5 | 6 / 8 / 6 | 6 / 5 / 6 |
| Tareas vistas, sin aprender (12) | 50 % | 42 % | 42 % |
| Plantillas nuevas (6) | 67 % | 83 % | 67 % |
| Todas (48) | 46 % | 62 % | 54 % |
| Acierto al primer intento (flujo) | 0 % | 0 % | 7 % |

Diferencias pareadas en el flujo (IC 95 % por bootstrap):

- **C1 − C0: +27 puntos [+7, +47], demostrable.**
- C3 − C0: +17 [0, +37], no demostrable.
- C3 − C1: −10 [−30, +10], no demostrable.

Sobre las 48 tareas: C1 − C0 = +17 [0, +33], en el límite.

## Lectura

1. **Primer efecto demostrable con un modelo real:** los apuntes (memoria externa sin tocar los pesos) mejoran cuánto
   resuelve el modelo mientras aprende: del 40 % al 67 %, de forma consistente en las 3 semillas.
2. **Los expertos, tal como están, no aportan sobre los apuntes** (57 % frente a 67 %, sin diferencia demostrable). Las
   causas son de diseño, no del modelo: su consulta no distingue reglas, devuelven solo 3 de 4–5 reglas y su fidelidad
   es del 48 %. No es una prueba de que «una memoria consolidada no sirva». Es una prueba de que esta implementación
   es débil.
3. **En los sondeos sin aprendizaje no hubo efecto** (12 tareas, mucho ruido). Con tan pocas tareas no se puede
   concluir; hay que medirlo con más.
4. **Los fallos que quedan son del modelo:** reglas que no aplica (R2 clases, R10 lista vacía, R9 escape) y errores de
   sintaxis con f-strings anidados.
5. Coste del sueño: 0,03 s de CPU en total frente a 2098 s de modelo. Consolidar en CPU es prácticamente gratis.

## Siguiente paso propuesto

Rediseñar los expertos con lo aprendido en v8.4–v8.7: una memoria indexada por regla (no por componente), con
confianza para aceptar cambios, que devuelva todas las reglas relevantes. Medirla contra C1 en el mismo laboratorio
real, con 3 semillas o más.

## v8.9: expertos por regla (C5, C6), 3 semillas, 54 tareas por condición

Cambios del experto (detalle en `drhen_agent/rule_experts.py`): memoria por regla, devuelve todas las reglas relevantes
(mismo componente, universales en al menos la mitad de los componentes, y por analogía TF-IDF con tareas parecidas),
cambios con 2 confirmaciones y auditoría por cobertura. Un primer predictor por regresión logística no transfería
(probabilidad ≈ 0 para precio, fecha y enlace en «producto») y se sustituyó. El umbral se ajustó dejando fuera cada
componente base, sin mirar «menu» ni «producto».

| | C0 sin memoria | C1 apuntes | C5 apuntes + expertos v2 | C6 solo expertos v2 |
|---|---|---|---|---|
| Flujo (30) | 50 % | 60 % | 57 % | 50 % |
| Vistas sin aprender (12) | 42 % | 58 % | 25 % | 50 % |
| Plantillas nuevas (12) | 17 % | 33 % | 42 % | 17 % |
| Todas (54) | 41 % | 54 % | 46 % | 43 % |

Ninguna diferencia es demostrable en esta ejecución (IC 95 % cruzan 0). Auditoría del experto: cobertura 98 % de las
reglas necesarias en tareas pasadas y 72–88 % dejando fuera el propio componente: **la memoria funciona como memoria**.

**Réplica del efecto de los apuntes:** en v8.8, C1 − C0 = +27 puntos en el flujo; aquí +10. Combinando las dos
ejecuciones (60 parejas): **+18 puntos [+3, +33]**. El efecto existe, pero es más pequeño que el de la primera medida.

**Hallazgo principal: el cuello de botella ya no es la memoria, es aplicar lo que se le da.** En las tareas fallidas con
expertos (C5 y C6), el 56 % de las reglas que seguían fallando al final (55 de 98) **estaban en la memoria entregada al
modelo**. Ejemplo: el apunte decía «type="submit" en formularios» y el modelo escribió `type="button"`. Con un modelo de
7B, entregar la regla correcta no garantiza que la cumpla. C6, con 3,7 reglas por tarea nueva, rinde igual que sin
memoria.

Consecuencias para el diseño:

1. Mejorar la memoria tiene un techo bajo con este modelo; casi la mitad de los fallos ya no son de memoria.
2. Lo que más puede ayudar ahora es **verificar el cumplimiento de las reglas recordadas antes de entregar el código**
   (una autocomprobación: «¿cumple tu código cada regla de la memoria?») o usar un modelo mayor.
3. Los expertos v2 no ganan a los apuntes en esta ejecución, pero tampoco se puede descartar un efecto pequeño en
   transferencia (42 % frente a 33 %, con solo 12 tareas).
