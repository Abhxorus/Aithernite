# Aithernite — experimentos, datos, registros y modelos
- `ssm/` — informes de la etapa SSM (barrido de lr, memoria a largo plazo, ablación multiescala, estabilidad, paso 3 parcial), programa `drhen_ssm_bench_v2.cpp` y el paquete SSM paso 2.
- `hyena/` — Hyena de cinco tareas (informe, tablas, código `exp_hyena/`, datos por semilla), diagnóstico, pila congelada (informes, resultados crudos y `fsrun/` con CSV y registros por corrida).
- `3dsc/` — `entrega_3dsc_v2` (diseño matemático corregido, abstención, M1), `entrega_A`, `entrega_A2`, `entrega_A2b`, `entrega_A3`, `entrega_portab`, `entrega_P1`, `entrega_P2`, `entrega_P3`; cada una con informe, `src/`, `datos/`. `informes_consolidados/` reúne los informes y diseños.
- `modelos/` — `models/s101..s103` (PackNet30: pesos y asignación de propiedad) y `Z0/s101`, `Z0/s102` (copias congeladas de Z0 usadas desde el experimento A2).
Los archivos `.delta` (listas de diferencias regenerables) se omiten por tamaño. Los programas se compilan desde `Aithernite_2_laboratorio.zip` (`experimentos/`).
Nota: la primera versión del diseño de memoria (con el error de `alloc = -1`) no se incluye; el diseño v2 lleva el aviso de corrección.
