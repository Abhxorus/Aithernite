# 3DSC — Formulación matemática de la dimensión de memoria

> **Corrección (13-dic, tras ejecutar la prueba M1):** la primera versión de este documento trataba los 4 960 parámetros con `alloc=−1` como «libres» y los dejaba fuera de cada configuración. Son parámetros **siempre activos** (no podables); excluirlos rompe el modelo. La contabilidad de §7.4 está recalculada con la definición correcta (la reconstrucción bit-exacta se verifica ahora contra los pesos reales, con precisión del cerebro idéntica). Las demás secciones no cambian.

**Estado:** diseño para revisión. No hay implementación de la arquitectura nueva. No se ha ejecutado ningún experimento nuevo.
**Lo único calculado:** los ejemplos numéricos pequeños y una contabilidad de almacenamiento sobre los pesos PackNet30 ya guardados (`analisis_memdim.py`, salida en `salida_analisis_memdim.txt`). Es análisis de datos existentes, no un experimento de la arquitectura propuesta.
**Informe de resultados experimentales:** no existe todavía (Parte IV, tras aprobación). Este documento no contiene resultados de entrenamiento.

---

## 0. Cómo entiendo la idea (por favor confirma o corrige)

Tu aclaración: *mismas neuronas, pero que recuerden varias configuraciones de cómo terminaron aprendiendo una tarea; como múltiples expertos apilados en capas de estados de las neuronas; sin aumentar el número de neuronas.*

Lo traduzco así:

- La **red operativa es plana** y fija: L capas, neuronas fijas, grafo de conexiones fijo.
- El «poste» de cada capa es una **pila de estados** `z = 1…Z`. Cada estado es una *configuración* de esa capa: los valores de las conexiones entrantes de cada neurona (pesos, sesgo, parámetros de normalización) tal como quedaron tras aprender una tarea.
- Un «experto» es **un estado de los mismos parámetros**, no un módulo nuevo. Elegir el experto = elegir `z`.
- En un instante dado solo **un** estado por capa está «materializado» y opera (salvo que se justifique combinar). La dimensión `z` es memoria, no cómputo paralelo.

Dos puntos de honestidad que condicionan todo el diseño (se justifican en §7):

1. **Estado = parámetros, no activaciones.** Las activaciones se recalculan en cada entrada y no se almacenan como memoria. Solo los parámetros (y máscaras) son memoria.
2. **Cota de información.** Guardar `Z` configuraciones independientes de `n` valores cuesta como mínimo `Z·n` valores. La dimensión `z` ahorra **únicamente en la medida en que las configuraciones comparten información** (valores iguales, conexiones heredadas, diferencias pequeñas). Si dos tareas necesitan valores distintos para el mismo parámetro, hace falta guardar ambos valores; ninguna notación lo evita. Por eso la formulación está construida alrededor del *compartir* y de su coste, no alrededor del tensor.

Granularidad: la base es **por capa** (`z_l`). Una extensión posible es **por neurona** (`z_{l,j}`, cada neurona elige su estado); la formulo (§2.6) pero no la propongo como primera prueba porque multiplica el problema de compatibilidad (§5).

---

## 1. Notación

| Símbolo | Significado |
|---|---|
| `L` | número de capas, `l ∈ {1..L}` |
| `E_l` | conjunto de coordenadas de parámetro de la capa `l`; `e=(i,j)` conexión de la neurona origen `i` a la destino `j`; el sesgo y la normalización se tratan como coordenadas con origen especial. `n_l = \|E_l\|` |
| `Z` | número de configuraciones almacenadas; `Z_max` presupuesto máximo |
| `z ∈ {1..Z}` | índice de configuración (coordenada de memoria) |
| `M_l(z) ∈ ℝ^{E_l}` | **configuración materializada**: valores efectivos de la capa `l` en el estado `z` (cero = conexión inactiva; para el cálculo, «ausente» y «peso 0» coinciden) |
| `M[l,z,i,j]` | forma tensorial: `M[l,z,i,j] = M_l(z)[(i,j)]` |
| `S_l(z) ⊆ E_l` | soporte (conexiones activas) de la configuración |
| `b_v, b_i` | bytes por valor (4 con float32) y por índice (4, o menos si se comprime) |
| `ρ_l(z)=\|S_l(z)\|/n_l` | densidad |
| `Θ_l` | **pool** de parámetros de la capa `l` (valores físicos almacenados) |
| `R_{l,z} ⊆ E_l` | conjunto de **referencias**: conexiones de la capa que el estado `z` lee del pool |
| `O_{l,z}` | **sobrescrituras** propias: `{(e, v)}` valores que solo existen para `z` |
| `π_l(z) < z` | padre de `z` (configuración derivada) |
| `Ω_{l,z}` | **parche** respecto al padre: `{(e, v)}` |
| `Φ_l` | operador de **materialización**: representación almacenada → `M_l(z)` |
| `ρ(x)` | enrutador: entrada → decisión |
| `ζ=(z_1..z_L)` | **tupla de configuración** de la red; `𝒞 ⊆ [Z]^L` conjunto de tuplas compatibles |

La red operativa con la tupla `ζ`:
`f_ζ(x) = g_L(…g_2(g_1(x; M_1(z_1)); M_2(z_2))…; M_L(z_L))`, con `g_l` el mismo operador de la capa `l` (Hyena, MLP, etc.) para todo `z`. **La arquitectura de cálculo no cambia.**

---

## 2. Definición formal de la estructura

Una **memoria de configuraciones** es `𝓜 = ({R_{l,z}, O_{l,z}, π_l(z)}, {Θ_l}, 𝒞, Z_max, B)` donde `B` es el conjunto de presupuestos (§6).

### 2.1 Tres representaciones de una configuración (la Parte II.3)

**A. Completa.** Se guarda `M_l(z)` entera.
`Φ^A_l(z) = M_l(z)`.

**B. Diferencial** (respecto a padre). Se guarda el parche `Ω_{l,z}` y el padre `π_l(z)`; hay una base `z_0` completa (o dispersa).
`Φ^B_l(z)[e] = v` si `(e,v)∈Ω_{l,z}`, y `Φ^B_l(π_l(z))[e]` en otro caso.
Se aplica recursivamente: profundidad de cadena `δ(z)`.
*Semántica de parche (sobrescritura de valor)*, no de resta: es **bit-exacta**. Una semántica aditiva `M(z)=M(π)+Δ` en float32 **no** es bit-exacta (ver ejemplo 3: 35,6 % de los valores se reconstruyen con error de ~1e-7). Solo se admite aditiva si se almacena el entero reinterpretado o se acepta tolerancia.

**C. Dispersa con referencias compartidas.** Se guardan referencias a un pool común más sobrescrituras:
`Φ^C_l(z)[e] = v` si `(e,v)∈O_{l,z}`; `Θ_l[e]` si `e∈R_{l,z}`; `0` en otro caso.

### 2.2 Relación entre A, B y C

- Toda familia de configuraciones es representable en las tres (con `O` o `Ω` completos, C y B degeneran en A). **No hay diferencia de expresividad; la diferencia es el coste** y qué operaciones son baratas.
- **PackNet es un caso particular de C:** un único pool `Θ_l`, `O=∅`, referencias *anidadas* `R_{l,1} ⊂ R_{l,2} ⊂ … ` y etiqueta de propietario por peso. Las máscaras anidadas se guardan como una etiqueta `owner(e) ∈ {−1,1..Z}` en `⌈log₂(Z+1)⌉` bits por peso, en vez de `Z` máscaras.
- B es el caso de C con referencias solo hacia un ancestro y sobrescrituras para todo lo que cambia.

### 2.3 Relaciones entre configuraciones (Parte II.4)

| Relación | Formalización |
|---|---|
| Independiente | `R_{l,z}∩R_{l,z'}=∅`, sin padre. Coste aditivo. Ahorro nulo (cota de §0). |
| Parcialmente compartida | `R_{l,z}∩R_{l,z'}≠∅`. Ahorro ∝ `\|R∩R'\|`. |
| Derivada | `π_l(z)=z'`; `Ω` pequeño. Ahorro ∝ `n−\|Ω\|`. |
| Reutiliza conexiones de varios aprendizajes | `R_{l,z} ⊆ ⋃_k R_{l,z_k}`: grado de participación `k(e)=#{z : e∈R_{l,z}}`. |
| Obsoleta | marca `u(z)=0` (no recuperable); sus parámetros con `k(e)=0` se vuelven reciclables (§6). |

### 2.4 Cuatro mecanismos de compartir (Parte II.4: modelados por separado)

1. **Compartir un parámetro**: mismo valor `Θ[e]` leído por varias configuraciones. Coste de memoria 1 valor. *Riesgo:* si se actualiza para una configuración cambia todas (interferencia; ejemplo 2). Regla: **un parámetro con `k(e)>1` es de solo lectura**; para modificarlo se hace copy-on-write (entra en `O`).
2. **Compartir una conexión**: la existencia del enlace `(i,j)` en `S`, con valores distintos por configuración. Es compartir *estructura* y no valor: ahorra el índice, no el valor. Útil en B/C con `Ω` denso en pocas conexiones.
3. **Compartir una señal calculada**: salida de la capa `l` reutilizada porque dos configuraciones comparten el prefijo. `h_l(x;ζ)` solo coincide si `z_1..z_l` son iguales (y la entrada también). Se modela como memoización con clave `(x, z_1..z_l)`. Ahorra **cómputo**, no memoria de parámetros; no es válida si algún `z_k` previo difiere.
4. **Compartir un circuito completo**: un subconjunto `C ⊂ ⋃_l E_l` que es *funcionalmente* una unidad (varias capas) usado por varias configuraciones. Requiere **cierre**: las conexiones del circuito deben estar todas en `R`, y las salidas del circuito consumidas igual por todos los usuarios. Es el mecanismo más fuerte y más difícil de validar (grupos funcionales: **fuera de alcance** hasta que haya resultados que lo justifiquen, según tus restricciones).

Estos mecanismos tienen costes y riesgos distintos y se medirán por separado en la Parte IV.

### 2.5 Compatibilidad entre capas

Con `Z` configuraciones por capa hay `Z^L` tuplas posibles, pero las capas se co-adaptan: la capa `l+1` aprendió esperando el rango de salida de la capa `l` *tal como estaba en su tarea*. Se define el conjunto de tuplas compatibles `𝒞`. Por defecto solo la **diagonal** `ζ=(z,…,z)`. Una tupla no diagonal solo entra en `𝒞` si hay evidencia medida de que el rendimiento no se degrada. Sin esto, «combinar componentes de varias configuraciones» falla en silencio (§8).

### 2.6 Extensión por neurona (no se propone como primera prueba)

Cada neurona destino `j` tiene su columna de entrada `M_l(z)[:,j]` como unidad. `z_{l,j}` elige estado por neurona. Reduce a por-capa si `z_{l,j}=z_l ∀j`. Aumenta el espacio de tuplas a `Z^{Σ n_l^{out}}` y agrava la co-adaptación entre neuronas de la misma capa. Se deja como línea futura.

---

## 3. Ecuaciones de almacenamiento

Notación: `n=n_l`; `Σ` sobre `z`.

| Estructura | Almacenamiento (por capa) |
|---|---|
| Tensor denso `M[l,z,i,j]` | `Z·n·b_v` |
| Lista de conexiones por configuración | `Σ_z ρ_z·n·(b_i+b_v)` |
| **A** completas | `Z·n·b_v` (denso) |
| **B** diferencial | `n_base·b + Σ_{z>0} \|Ω_z\|(b_i+b_v) + Z·b_ptr` |
| **C** dispersa | `n·b_v + L_lab + Σ_z \|O_z\|(b_i+b_v)` con `L_lab = n·⌈log₂(Z+1)⌉/8` bytes (anidadas) o `n·Z/8` (máscaras generales) |

Condiciones de ruptura:
- La lista de conexiones gana al denso si `ρ(b_i+b_v) < b_v`, es decir `ρ<0,5` con índices de 32 bits. Con máscara de bits en vez de índices, gana si `ρ·b_v + 1/8 < b_v`, o sea casi siempre para `ρ<0,9`.
- B gana a A si `|Ω_z| < n/2` (índices de 32 bits). Es el caso «derivada».
- C gana si el solapamiento entre configuraciones es alto y `|O|` pequeño; su coste crece solo como `log Z` bits por peso (etiqueta) o `Z` bits por peso (máscaras).

**Cota inferior de información:** `S ≥ H(𝓜)`, la longitud de descripción del conjunto de configuraciones. Para configuraciones independientes `≈ Z·n·b_v`. Ninguna representación la rompe.

**Escalado analítico** (capa `d×d`, float32, de `analisis_memdim.py`):

| d | Z | denso `Z·d²·4` | lista (ρ=0,3, idx32) | pool+máscaras (`Z` bits/peso) | pool+etiqueta (`⌈log₂(Z+1)⌉` bits) |
|---|---|---|---|---|---|
| 32 | 5 | 20 480 | 12 288 | 4 736 | 4 480 |
| 32 | 100 | 409 600 | 245 760 | 16 896 | 4 992 |
| 256 | 20 | 5 242 880 | 3 145 728 | 425 984 | 303 104 |
| 1024 | 100 | 419 430 400 | 251 658 240 | 17 301 504 | 5 111 808 |

**Advertencia** sobre esta tabla: los dos últimos casos suponen que las `Z` configuraciones **solo eligen subconjuntos del mismo pool** (sin valores propios). Eso solo es posible con configuraciones anidadas/compatibles de PackNet; `Z=100` configuraciones que lean el *mismo* pool de `d²` valores no pueden representar `100` funciones arbitrariamente distintas. La capacidad real es el tamaño del pool, no `Z`. Esto es lo que limita a PackNet (en nuestros datos, la asociación llega a solo ≈0,57: capacidad, no olvido).

---

## 4. Recuperación y su coste (operaciones, sin dinámica compleja)

Se separan cinco operaciones primitivas:

1. `ROUTE(x) → (z*, s)`: enrutador (A buffer / B prototipos / D representación interna). Coste del enrutador: propio (medido en el informe de enrutamiento: B 264 B/tarea; D 512 B/tarea y un paso extra de red ≈2× cómputo).
2. `DECIDE(s) → {ACEPTAR z, COMBINAR (z_1..z_K; α), AMBIGUO, DESCONOCIDO, DEGRADADO}`: política de abstención (diseño en el documento de abstención).
3. `MATERIALIZE(l,z) → M_l(z)`.
4. `SWITCH(l, z→z')`: cambio incremental.
5. `INFER`: coste del forward base, sin cambio.

**Costes**

| Operación | A | B (cadena δ) | C |
|---|---|---|---|
| `MATERIALIZE` desde cero | `O(n)` copia (o `O(1)` si residente) | `O(n + Σ_{k≤δ}\|Ω_k\|)` | `O(n)` (escaneo de etiquetas) |
| `SWITCH z→z'` | `O(n)` | `O(\|Ω\| de la ruta entre z y z'\|)` | `O(\|R_z Δ R_{z'}\| + \|O_z\|+\|O_{z'}\|)` |
| `INFER` (una `ζ`) | `Σ_l d_in·d_out` por posición, **idéntico** a la red base | idem | idem |
| `COMBINAR` K configs a nivel de parámetros | `O(K·n)` por materialización | `O(K(n+Σ\|Ω\|))` | `O(K·n)` |
| `COMBINAR` K configs a nivel de salidas | `K×` el `INFER` | `K×` | `K×` |

Consecuencias (no se afirma ventaja de la dimensión en sí):
- El **forward no se acelera**: la memoria no reduce FLOPs; una máscara de `ρ=0,3` solo ahorra cómputo si el núcleo explota esparcidad, y en nuestro C++ denso no ocurre.
- La ventaja medible es de **memoria** (§3) y de **coste de cambio** `SWITCH`, proporcional a la diferencia entre configuraciones, no a `n`.
- `ROUTE` + `DECIDE` añaden coste fuera de la red; es el coste dominante cuando el enrutador es D.

**Recuperación sin identidad de tarea.** `ζ = DECIDE(ROUTE(x))`. Resultados posibles y acción:
- ACEPTAR `z` → `MATERIALIZE/SWITCH` y `INFER`.
- COMBINAR → solo si `(z_1,…,z_K)` tiene justificación medida (puntuaciones casi iguales *y* evidencia en validación de que la mezcla no empeora); en el primer experimento **no se implementa**.
- AMBIGUO → no se elige una única configuración sin más información (abstención o respuesta de «ambigua»).
- DESCONOCIDO → ninguna configuración adecuada: devolver «no sé» y, opcionalmente, señal de que podría asignarse una nueva `z` (aprendizaje posterior fuera del alcance).

---

## 5. Complejidad

**Temporal** (tabla de §4). Resumen: `INFER` constante respecto a la dimensión de memoria; `MATERIALIZE` lineal en `n`; `SWITCH` en C proporcional a la diferencia entre configuraciones (en PackNet anidado, `|owned_z|`); B penaliza con la profundidad de cadena `δ` (mitigación: aplanar cuando `δ>δ_max`).

**Espacial** (tabla de §3). Resumen: A y tensor denso `O(Z·n)`; B `O(n + Σ|Ω|)`; C `O(n + n·log Z + Σ|O|)`. Memoria de trabajo durante inferencia: una sola configuración materializada, `O(n)`, más memoria auxiliar del enrutador.

---

## 6. Comparación: tensor denso vs. grafo disperso vs. diferencial (y C)

| Criterio | Tensor denso | Lista/grafo disperso | B diferencial | C dispersa con referencias |
|---|---|---|---|---|
| Almacenamiento | `Z·n` | `Z·ρ·n` | `n + Σ\|Ω\|` | `n + n log Z + Σ\|O\|` |
| Acceso aleatorio `M[l,z,i,j]` | `O(1)` | `O(log ρn)` o hash | `O(δ)` | `O(1)` si `e∈R`, hash si `e∈O` |
| `MATERIALIZE` | copia | `O(ρn)` | `O(n+Σ\|Ω\|)` | `O(n)` |
| `SWITCH` | `O(n)` | `O(ρn)` | `O(Σ\|Ω\|)` | `O(\|diff\|)` |
| Reutilización explícita | no (copias) | no | parcial (herencia) | sí (`k(e)` por parámetro) |
| Riesgo de interferencia | ninguno (copias) | ninguno | bajo (parche solo en hijo) | **real** (`k(e)>1` → copy-on-write) |
| Reconstrucción exacta | sí | sí | sí (parche) / no (aditivo float32) | sí |
| Escala con `Z` | lineal | lineal | `≈ n + Z·δ̄` | casi plano |

Conclusión de diseño: el **tensor denso es la notación, no la implementación**. Para el primer experimento se compararán A (referencia), B y C, como indicas.

---

## 7. Ejemplos numéricos (calculados con `analisis_memdim.py`)

### 7.1 Dos capas, tres configuraciones

Capas `2×2`. Pool `Θ_1=[[0,8, −0,5],[0,3, 0,9]]`, `Θ_2=[[1,0, 0,4],[−0,7, 0,6]]`. Referencias:

| capa | z=0 | z=1 | z=2 |
|---|---|---|---|
| 1 | todas menos (1,0) | todas | (0,0),(1,1) |
| 2 | todas menos (1,1) | todas menos (1,1) | todas, con override `W_2[1,0]=−0,2` |

Con `x=[1,2]`: salidas `y(z=0)=[0,061, 0,266]`, `y(z=1)=[0,282, 0,354]`, `y(z=2)=[0,475, 0,834]`.
- Tensor denso: `2·3·2·2 = 24` valores = 96 B.
- C: pool de 8 valores (32 B) + máscaras de 24 bits (3 B) + 1 override (5 B) = 40 B.
(En este tamaño minúsculo la diferencia es solo ilustrativa.)

### 7.2 Una conexión reutilizada por varias configuraciones

La conexión `W_2[0,1]` es leída por z=0,1,2; `W_1[0,1]` por z=0,1. Si para mejorar z=1 se actualiza `W_1[0,1]` de −0,5 a +0,9 **directamente en el pool**:
- antes `y(z=0)=[0,061, 0,266]` → después `[−0,030, 0,266]`: **z=0 cambia sin haberse entrenado**.
Con copy-on-write (override propio de z=1, 5 B) `y(z=0)` y `y(z=2)` no cambian. Esto es olvido catastrófico en miniatura y justifica la regla «`k(e)>1` ⇒ solo lectura».

### 7.3 Reconstrucción desde diferencias

`base=[0,80, −0,50, 0,30, 0,90]`; `c1` = base con `[1]=−0,45, [3]=1,10` (parche de 2); `c2` = `c1` con `[0]=0,85` (parche de 1).
`c2 = Ω_2(Ω_1(base)) = [0,85, −0,45, 0,30, 1,10]`: **bit-exacto**. (En 4 valores el índice pesa y el diferencial no ahorra: 31 B frente a 48 B no es evidencia a escala.)
Con semántica aditiva float32 sobre 10⁶ valores aleatorios: 35,6 % se reconstruyen sin exactitud de bit (error máx. 4,8e-7).

### 7.4 Contabilidad sobre los pesos PackNet30 guardados (3 semillas, 39 808 parámetros, 5 tareas)

Es un **análisis de pesos existentes**, no un experimento nuevo. Los tres modelos dan idénticos recuentos (PackNet30 conserva una fracción fija por capa).

| Representación | Bytes | Relativo a A | Reconstrucción de las 5 configuraciones |
|---|---|---|---|
| A completas (5×39 808×4 B) | 796 160 | 1,00× | exacta |
| B diferencial (base dispersa idx+val + parches idx+val) | 318 464 | 0,40× | **bit-exacta** |
| B′ diferencial con base densa | 354 208 | 0,44× | bit-exacta |
| C dispersa (pool 159 232 B + etiquetas de 3 bits 14 928 B) | 174 160 | 0,22× | **bit-exacta** |

Datos del uso: 34 848 parámetros están asignados a una tarea y 4 960 son **siempre activos** (`alloc=−1`: normalizaciones/sesgos/skip no podables, compartidos por las 5 configuraciones). Participación `k(e)=1..5`: 8 334, 3 588, 5 130, 7 320, 15 436 (10 476 de la tarea 1 + 4 960 siempre activos); media 3,45 configuraciones por parámetro. Al terminar la tarea 5 no queda capacidad podable sin asignar (PackNet30 asigna el 30 % de lo libre en cada tarea y la última recibe el resto).
Reconstruir la configuración 4 en NumPy (indicativo, CPU compartida): copia de residente ≈4 µs; C ≈12 µs; B (cadena de 4 parches) ≈17 µs. (Las medidas en C++ sobre el cerebro real están en el informe de resultados M1.) Todos despreciables frente al forward y frente al enrutador; no es una medida de rendimiento de la arquitectura.

**Cómo leerlo, con cuidado:** C ocupa 0,22× de A, pero **esta estructura anidada es consecuencia del algoritmo PackNet** (la configuración `t` contiene la `t−1` por construcción). El resultado no muestra que una dimensión de memoria *nueva* aporte más que PackNet; muestra que PackNet ya es una representación compacta de tipo C. Faltan además fuera de la cuenta: 5 cabezas por tarea y parámetros no podables (normalizaciones, sesgos). Lo que la dimensión de memoria añadiría sobre PackNet debe venir de **lo que PackNet no puede hacer**: configuraciones no anidadas, derivadas con sobrescrituras, reciclado, y recuperación con rechazo (§9).

---

## 8. Limitaciones y posibles fallos

1. **Capacidad:** el pool tiene `n` valores. Más configuraciones no crean capacidad. PackNet30 ya muestra el síntoma (asociación ≈0,57).
2. **Interferencia por parámetros compartidos:** `k(e)>1` exige solo lectura o copy-on-write; los overrides crecen y erosionan el ahorro. El umbral de «no merece compartir» debe medirse.
3. **Co-adaptación entre capas:** tuplas no diagonales pueden fallar sin aviso (§2.5).
4. **Cadenas diferenciales largas:** coste de `MATERIALIZE` y fragilidad (un ancestro corrupto invalida descendientes). Mitigar con límite `δ_max` y aplanado.
5. **Aliasing e identificabilidad:** si la entrada es un prompt válido de otra tarea (p. ej. la vista «neutra» de reverse = prompt válido de copy-48), **ningún enrutador** puede distinguir; no es fallo de memoria ni de router. Detalle en el documento de abstención.
6. **Sensibilidad al enrutador:** la recuperación hereda sus fallos: con marcadores ausentes, A y B alcanzan 0,264/0,215 (frente al oráculo 0,921) y casi no abstienen. Una dimensión de memoria con un mal enrutador solo organiza mejor el error.
7. **Aritmética:** parche = exacto; aditivo en float = no exacto (ejemplo 7.3).
8. **Coste de gestión:** índices, etiquetas y metadatos pueden superar el ahorro en capas pequeñas (ejemplo 7.1/7.3).
9. **Sin ventaja de cómputo por sí misma:** el forward es idéntico. Cualquier ventaja es de memoria, de coste de cambio, de organización/reutilización o de recuperación; así debe reportarse.
10. **Recuperación combinada** (K configs) multiplica el coste de inferencia o de materialización y puede dar un híbrido que ninguna tarea ha visto; no se implementa hasta justificarla.
11. **Presupuesto y reciclaje:** reciclar parámetros con `k(e)=0` es seguro; reciclar con `k(e)>0` destruye conocimiento. Hace falta contabilidad de referencias exacta; un error aquí es silencioso.

---

## 9. Comparación con PackNet, memoria externa, redes multicapa y plasticidad estructural

| Enfoque | Qué comparte con la formulación | Qué la distingue / qué no resuelve |
|---|---|---|
| **PackNet** | Pool único + máscaras anidadas = caso particular de C; reconstrucción exacta | Solo anidadas; sin sobrescrituras ni derivadas; sin rechazo; capacidad fija sin reciclado; necesita identidad de tarea |
| **Memoria externa** (memoria asociativa/NTM, bancos de parámetros) | Almacén separado de la red operativa; recuperación por clave | Aquí lo recuperado son *parámetros de una capa* (configuración), no activaciones/entradas; el coste es de materialización, no de lectura por entrada |
| **Redes multicapa** (supra-adyacencia; capas = relaciones) | Estructura con índice extra `z` y conexiones intra/inter-capa | En redes multicapa las capas **coexisten** en el cálculo; aquí los cortes `z` son **alternativas mutuamente excluyentes**: no hay acoplamiento inter-`z` en el forward |
| **Plasticidad estructural** (nacimiento/poda de conexiones) | Cambio de la conectividad por reglas de uso | La estructural *modifica* una única red; aquí se **conservan** varias configuraciones y se elige una. Útil como política para `R`, poda y reciclaje |
| **Mixtura de expertos** | «Expertos» elegidos por un enrutador | Los expertos de MoE son módulos distintos con parámetros propios (crece con el nº de expertos); aquí son estados de los mismos parámetros |

---

## 10. Presupuesto y crecimiento (Parte II.6) — formulación

Presupuestos: `Z ≤ Z_max`; `|⋃_z R_{l,z}| ≤ β_l·n_l` (conexiones protegidas); `Σ|O| ≤ γ·n` (sobrescrituras); `δ ≤ δ_max`.
- **Reutilización:** antes de crear `z` nuevo, evaluar si el aprendizaje cabe como derivada (`|Ω|` pequeño) de una `z` existente.
- **Compresión:** cuantizar valores de configuraciones de baja prioridad (pérdida medida, no supuesta); codificar índices con bitmap/delta.
- **Consolidación:** fundir `z`, `z'` si `\|M(z)−M(z')\|` y la diferencia funcional en validación están bajo umbral; aplanar cadenas largas.
- **Poda de redundancia:** eliminar de `O` lo que iguale al pool.
- **Reciclaje:** liberar `e` solo si `k(e)=0` tras marcar obsoletas configuraciones (`u(z)=0`); registrar cuántos parámetros recuperables hay (en PackNet30 no hay parámetros podables libres tras la última tarea; los 4 960 `alloc=−1` son siempre activos y **no** reciclables).
- **Neuronas fijas:** ningún operador cambia `L` ni el ancho; crece solo `{R,O,Ω,π}`.
Todo esto se define y se mide; **nada se implementa** antes de la revisión.

---

## 11. Qué tendría que demostrarse (criterios para la Parte IV)

La dimensión de memoria está justificada **solo si**, frente a PackNet30 convencional con las mismas semillas, tareas y pasos:
1. reconstruye las configuraciones sin pérdida de precisión (bit-exacta o dentro de tolerancia declarada);
2. usa menos RAM/disco que guardar copias, contando índices, etiquetas, cabezas y metadatos;
3. el coste de `SWITCH`/`MATERIALIZE` es compatible con el de inferencia;
4. no aumenta el olvido por compartir (medido: precisión previa tras aprender cada tarea nueva);
5. aporta algo que PackNet no ofrece (derivación no anidada, reciclaje, recuperación con rechazo), con una prueba que lo exhiba.
Si no, la conclusión será que PackNet ya es la representación adecuada y la dimensión es solo notación.

## 12. Archivos

- `analisis_memdim.py`, `salida_analisis_memdim.txt`, `contabilidad_packnet30.json`: ejemplos y contabilidad (reproducibles; usan `mt/models/s101..s103`).
- No se modificó ningún archivo del laboratorio, de Hyena, SSM o H-A-H-A-H, ni se tocaron checkpoints.
