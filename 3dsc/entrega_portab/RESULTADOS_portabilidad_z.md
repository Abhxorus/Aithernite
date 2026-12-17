# Prueba de portabilidad de z (aplicar configuraciones de A3 sobre otras bases)

Programa independiente (`src/drhen_portab.cpp`); no entrena, solo carga los archivos de A3 (`Z1_grad.delta` K=1 000 y 3 000, `Z1_scratch.delta`, `Z0.bin`), los aplica a distintas bases y evalúa con el mismo protocolo (200 secuencias, misma semilla de evaluación). Nada original modificado. Rótulos: [MEDIDO], [CALCULADO] (aritmética sobre tamaños medidos), [INTERPRETACIÓN].

## 1. Resultados [MEDIDO] — T2 = asociación (cabeza 1)
Cada fila: el delta de la semilla indicada aplicado sobre la base indicada.

| Configuración guardada | Base sobre la que se aplica | s101 | s102 |
|---|---|---|---|
| Delta Z1 (grad K=1 000) | Z0 de su semilla (referencia) | 0,366 | 0,416 |
| | red sin entrenar, misma init | 0,023 | 0,089 |
| | red sin entrenar, semilla 999 | 0,089 | 0,098 |
| | Z0 de la otra semilla (entrenada en T1) | 0,080 | 0,089 |
| Delta Z1 (grad K=3 000) | Z0 de su semilla (referencia) | 0,393 | 0,448 |
| | red sin entrenar, misma init | 0,133 | 0,159 |
| | red sin entrenar, semilla 999 | 0,083 | 0,096 |
| | Z0 de la otra semilla | 0,085 | 0,073 |
| Red desde cero guardada como **configuración completa** (38 048 deltas + resto comprobado, o vector denso de 39 808) | cualquiera de las 4 bases | 0,609 | 0,608 |

- Sobre su propia Z0 los deltas **reproducen exactamente** el valor de A3 (control). 
- Sobre cualquier otra base los deltas Z1 caen a 0,02–0,16, es decir, al nivel del azar (~0,10) o por debajo; no transportan la tarea.
- La configuración completa da **el mismo resultado en las 4 bases** (0,609 / 0,608; el vector denso es bit a bit igual a la red original tras aplicarlo). El delta disperso de la red desde cero también funciona en cualquier base porque los 1 760 parámetros que coinciden con Z0 son los de ranuras de cabeza no usadas y el token 0, que no influyen en T2 [INTERPRETACIÓN, no comprobado parámetro por parámetro].

## 2. Coste de memoria
Medido: Z0 y la red densa = 159 232 B; delta Z1 = 8 + 8·exclusivos B (K=1 000: 12 616 B; K=3 000: 28 616 B); delta de la red desde cero = 304 392 B (mayor que la red densa).
[CALCULADO] para una pila de m configuraciones, suponiendo todos los deltas del tamaño medido:

| Esquema | m=2 | m=5 | ¿Portable a red no entrenada? |
|---|---|---|---|
| Redes densas independientes (z completa) | 318 464 B | 796 160 B | **Sí** |
| Z0 + deltas K=1 000 | 171 848 B (−46 %) | 209 696 B (−74 %) | No: necesita Z0 |
| Z0 + deltas K=3 000 | 187 848 B (−41 %) | 273 696 B (−66 %) | No: necesita Z0 |

Para usar un delta hay que tener Z0 en memoria; esos 159 232 B no se cuentan por z pero sí por pila. Recuerda que los deltas de A3 no llegaron a aprender asociación (0,37–0,45); el ahorro no equivale a la capacidad de la red densa (0,61, tampoco convergida).

## 3. Conclusión [INTERPRETACIÓN]
- z completa → portable y exacta, pero sin ahorro (coste lineal en m).
- z como delta → ahorro grande en pila, pero **solo aplicable sobre su base Z0**; sobre una red sin entrenar o con otra base da azar. Esto respalda lo medido: la portabilidad y el ahorro se excluyen en el diseño actual.
- Quedó sin probar si hay una forma de delta transferible entre bases (p. ej. misma inicialización con base distinta de Z0) o un formato intermedio. Una sola tarea (asociación), dos semillas, tareas de A3 no convergidas.
