# Prueba de estrés de la memoria con contraste (v8.4)

Programa: `apps/drhen_cl_stress.cpp`. Resultados: `reports/cl_stress/` (`summary.md`, `results.csv` por fase).
Mismo mundo de puertas que v8.3 (`docs/cl_bench.md`). MLP y GRU de ≈ 27 000 parámetros, 10 semillas con un mundo
propio cada una, ≈ 16 min en 2 hilos.

## Qué se probó

| Escenario | Secuencia | Pregunta |
|---|---|---|
| S1 cambios repetidos | A v0 → B → A v1 (cambian 2 colores) → A v0 (la regla vieja vuelve) → A v2 (cambian otros 2) | ¿Se adapta una y otra vez? ¿Recupera rápido una regla que vuelve? |
| S2 ruido | A → B → A v1, con un 10 % de etiquetas de entrenamiento falsas | ¿Un dato erróneo corrompe la memoria? |
| S3 contexto | Castillo y cueva empiezan con la misma regla; después cambia solo el castillo | ¿El cambio en un contexto se filtra al otro? |

| Memoria | Comportamiento |
|---|---|
| `sin_memoria` | Solo la red |
| `repeticion` | Reservorio de 1000 ejemplos que nunca se corrige |
| `contraste` | Contraste ingenuo (v8.3): una sola etiqueta distinta borra lo viejo de esa situación |
| `confianza` | Cambia la etiqueta de una situación solo tras 3 observaciones nuevas coincidentes |
| `versionada` | Como `confianza`, pero guarda las versiones anteriores: si una vuelve, la restaura con 2 observaciones y recupera sus ejemplos |

Se mide la **red sola** y el **sistema**: la memoria responde las situaciones que conoce y la red, el resto.

## Resultados clave (medias de 10 semillas; «red / sistema»)

**S2, ruido 10 %:**

| Memoria (GRU) | A tras B | Cambiadas en A v1 | B final | Cambios de memoria: falsos / total |
|---|---|---|---|---|
| sin_memoria | 6 / 6 % | 100 / 100 % | 5 / 5 % | — |
| repeticion | 95 / 100 % | 89 / **16 %** | 97 / 100 % | — |
| contraste | 92 / **89 %** | 100 / **87 %** | 94 / **90 %** | **1389 / 2661** |
| confianza | 100 / 100 % | 100 / 100 % | 100 / 100 % | **0** / 21 |
| versionada | 100 / 100 % | 100 / 100 % | 100 / 100 % | **0** / 22 |

El MLP da el mismo patrón. El contraste ingenuo hizo 1389 cambios equivocados por el ruido, y el sistema completo
responde **peor que la red sola**. Con confianza no hubo ningún cambio falso. Los ~21 cambios verdaderos
incluyen los 12 que exige la regla nueva y ~9 correcciones de situaciones cuya primera observación fue ruido: la
memoria con confianza también se autocorrige.

**S3, contexto (cueva, colores que cambiaron solo en el castillo; deben seguir con la regla vieja):**

| | sin_memoria | repeticion | contraste | confianza | versionada |
|---|---|---|---|---|---|
| MLP | **1 %** | 99 / 100 % | 100 % | 100 % | 100 % |
| GRU | **1 %** | 100 % | 100 % | 100 % | 100 % |

Sin memoria, el cambio en el castillo se filtra por completo a la cueva. Con memoria (salvo la repetición
ingenua, que además no termina de aprender el cambio: 82–85 % en la red y 15 % en el sistema), ambos contextos
quedan bien.

**S1, cambios repetidos (ejemplos hasta 90 % en lo que cambió, mediana, red / sistema):**

| Memoria (MLP) | Cambio 1 | Vuelve v0 | Cambio 2 | B final |
|---|---|---|---|---|
| sin_memoria | 752 / 752 | 512 / 512 | 512 / 512 | 9 % |
| repeticion | 1504 / nunca | 512 / 256 | 1760 / nunca | 96 / 100 % |
| contraste | 512 / 256 | 256 / 256 | 512 / 256 | 100 % |
| confianza | 752 / 256 | 512 / 512 | 512 / 256 | 100 % |
| versionada | 752 / 256 | 256 / 256 | 512 / 256 | 99 / 100 % |

## Lectura

1. **Predicción confirmada: el contraste ingenuo no tolera el ruido.** Con un 10 % de datos falsos, la mitad de
   sus cambios de memoria son errores y el sistema empeora respecto de la red sola. **Exigir confirmación (3
   observaciones coincidentes) lo resuelve por completo** en esta prueba: cero cambios falsos, retención y
   adaptación del 100 %.
2. **La memoria resuelve la interferencia entre contextos.** Sin ella, aprender que el castillo cambió borra la
   regla de la cueva para esos colores (1 %). Con ella, ambos contextos se conservan.
3. **La repetición que nunca se corrige es la peor memoria cuando el mundo cambia.** En los tres escenarios tarda
   o no llega a adaptarse, y como memoria directa responde con la regla vieja (15–16 %).
4. **Predicción solo a medias: la memoria versionada no demostró ventaja clara.**
   - La regla que vuelve se recupera rápido con casi todas las memorias.
   - Incluso la red sin memoria la reaprende en ~512 ejemplos, frente a 752 la primera vez: el rastro en los pesos
     ayuda.
   - El versionado solo compensa el retraso que introduce la confianza (MLP: 256 frente a 512 ejemplos para la
     red), a cambio de un 25 % más de memoria.
   - La resolución de la medida (cada 250 ejemplos) es demasiado gruesa para distinguir diferencias menores.
   - Para probar el versionado haría falta un mundo donde reaprender cueste mucho más.
5. **Mejor opción global: memoria con confianza** (o versionada si importa recuperar reglas antiguas). Es robusta
   en los tres escenarios con MLP y con GRU. La arquitectura, otra vez, apenas cambia nada.

## Límites

- **La memoria recibe la identidad exacta de cada situación** (lugar, color, forma). En el mundo real, decidir qué
  cuenta como «la misma situación» es el problema difícil, y aquí está resuelto de antemano. Es la limitación más
  importante.
- El ruido es aleatorio y uniforme. Un error sistemático (siempre la misma etiqueta falsa) podría engañar a la
  confianza.
- Solo se probó un umbral (3). Un umbral más alto protege más contra el ruido pero se adapta más lento; no se
  midió ese compromiso.
- Las redes generalizan casi al 100 %: el mundo sigue siendo fácil para ellas.

## Relación con Agent Lab

Agent Lab ya consolida en los expertos solo apuntes **verificados por una prueba que pasó**, que es una forma de
confianza. Además, los apuntes nunca se borran y gana el verificado más reciente, que es una forma de
versionado. Esta prueba respalda ese diseño. Sugiere un ajuste: que una contradicción entre apuntes exija más de
una verificación antes de desplazar a un apunte antiguo bien establecido.
