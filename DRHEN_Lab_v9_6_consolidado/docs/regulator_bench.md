# Regulador contextual v8.7 — descubrir que un atributo empezó a importar

Programa: `apps/drhen_regulator_bench.cpp`. Resultados: `reports/regulator_bench/` (`summary.md`, `results.csv`).
10 semillas; ≈ 90 s en 2 hilos.

## Pregunta

En v8.6 la relevancia de cada atributo venía de la red congelada, que solo sabe lo que importaba antes. Aquí la
iluminación, antes irrelevante, empieza a decidir la palanca (con luz apagada cambia). ¿Puede el sistema
descubrirlo a partir de lo que observa, solo donde hace falta y sin dejarse engañar?

## Diseño

1. **Fase 1:** una red MLP aprende la regla antigua y se congela.
2. **Fase 2:** llegan 1500 observaciones con un 5 % de ruido aleatorio. Se evalúan todas las situaciones conocidas
   con las 4 iluminaciones.
3. **Escenarios:**
   - **A:** la iluminación importa en las 96 situaciones.
   - **B:** importa solo en las 48 del castillo.
   - **C:** importa solo en las 8 de un color del castillo.
   - **D:** nada cambia, pero las observaciones con posición 3 (un «sensor») mienten siempre de la misma forma.
     Es una prueba de estrés.
4. **Variantes:**
   - `red_congelada`: la red de la fase 1, sin tocar.
   - `relevancia_fija`: memoria por lugar, color y forma, con la relevancia de v8.6; responde con la mayoría.
   - `red_reentrenada`: la red sigue aprendiendo; guarda todas las observaciones y repasa 48 por cada 16 nuevas.
   - `division`: si los recuerdos de una situación se contradicen, busca el atributo que mejor separa sus
     resultados y divide solo esa situación. Valida dejando uno fuera, así no divide por casualidad.
   - `division_compartida`: como `division`, pero si ya hay al menos 3 situaciones divididas por un atributo, a
     las demás les basta menos evidencia. La relevancia funciona como hipótesis compartida.
   - `division_activa`: como `division`, pero ante una contradicción pide al mundo observaciones que difieren en un
     solo atributo, un experimento controlado. El mundo responde con su ruido. Presupuesto: 400 peticiones.

## Resultados (acierto en las situaciones que cambiaron; acierto total)

| Variante | A global | B solo castillo | C solo un color | D sensor mentiroso (total) |
|---|---|---|---|---|
| red_congelada | 0 % (50 %) | 0 % (75 %) | 0 % (96 %) | **100 %** |
| relevancia_fija | 50 % (50 %) | 50 % (75 %) | 45 % (96 %) | 97 % |
| red_reentrenada | 58 % (65 %) | 68 % (86 %) | 87 % (99 %) | 90 % |
| division | 89 % (89 %) | 90 % (95 %) | 90 % (99 %) | **82 %** |
| division_compartida | **93 %** (92 %) | 92 % (96 %) | 90 % (99 %) | **78 %** |
| division_activa | 92 % (91 %) | **94 %** (97 %) | **93 %** (100 %) | 82 % |

Divisiones al final, por semilla. En A: 80–87 de 96 situaciones divididas correctamente por iluminación, 0
divisiones innecesarias. En C: 7–8 de 8, con 0–0,2 innecesarias. La división encuentra **dónde** importa la
iluminación sin dividir donde no importa. En D: 64–82 divisiones innecesarias, casi todas por posición, el atributo
del sensor mentiroso.

Velocidad: con 1500 observaciones (≈ 15 por situación) la detección es lenta. La mediana para llegar al 90 % está
entre 1200 y 1500, y en A varias semillas no llegan. Compartir evidencia reduce las que no llegan de 5 a 2 de 10.

## Lectura

1. **Una estadística sencilla sobre los recuerdos en conflicto descubre la nueva relevancia, y además en su
   contexto.** El mismo mecanismo resuelve A (en todas partes), B (en un lugar) y C (en un color de un lugar) sin
   enumerar combinaciones, y casi sin divisiones innecesarias. Responde a la pregunta de la revisión: para esto no
   hizo falta un regulador complejo.
2. **La relevancia fija no puede verlo**, como se predijo: se queda en el 50 % de lo cambiado (mezcla luz encendida y
   apagada). La red congelada, en el 0 %.
3. **La vía neuronal se queda atrás con estos datos.** Aun repasando todas las observaciones, la red reentrenada
   aprende la nueva dependencia despacio: la relevancia de la iluminación sube solo hasta el 30 % en A. La memoria
   que divide saca partido de cada observación mucho antes. Con más datos o más pasadas la red mejoraría; no se
   midió hasta dónde.
4. **Los experimentos controlados ayudan, pero poco.** La versión activa es la mejor en B y C y reduce las
   divisiones por atributo equivocado, a cambio de 400 observaciones más (+27 % de memoria).
5. **Compartir la hipótesis acelera, pero también propaga errores.** En A mejora la detección; en D extiende la
   división equivocada por el sensor (de 64 a 82 situaciones).
6. **La predicción sobre el sensor mentiroso se cumplió.** Con observaciones solamente, «un sensor que siempre miente
   igual» es indistinguible de «el resultado depende de ese sensor». El mecanismo que descubre relevancia nueva es
   justo el que se deja engañar: la división baja al 82 % (78 % compartida), cuando no hacer nada da 97–100 %. Ni
   siquiera los experimentos activos ayudan, porque al preguntar a ese sensor vuelve a mentir. **Más flexibilidad
   implica más credulidad.**

## Qué haría falta para D

Comprobar contra el mundo, no contra el informe: actuar y ver si la puerta se abre, que es lo que hacen las pruebas
de Agent Lab, o modelar la fiabilidad de cada fuente (comparar fuentes entre sí cuando hablan de lo mismo). Con
observaciones de una sola fuente no hay solución, y conviene que el sistema lo sepa.

## Límites

- Las divisiones son de un solo nivel (una situación se divide por un atributo, no por varios encadenados).
- Los atributos llegan ya separados (ver los límites de v8.6).
- Una sola configuración de umbrales para la división; no se exploró su compromiso entre velocidad y falsas
  divisiones.
- La red reentrenada usa la misma tasa y repaso en todos los escenarios; podría rendir más con otros ajustes.
