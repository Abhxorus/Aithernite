# Entrega 3DSC v2 (13-dic-2026)

Informes (separados): 
- DISENO_matematico_dimension_memoria.md  (diseño; con aviso de corrección)
- DISENO_experimento_abstencion.md        (diseño; anexo de desviaciones)
- RESULTADOS_abstencion.md                (resultados ejecutados, 2 iteraciones)
- RESULTADOS_M1_memoria.md                (resultados ejecutados: almacenamiento/recuperación)

src/: drhen_route_bench2_it1.cpp (iteración 1 tal cual), drhen_route_bench2.cpp (con `--it2`), drhen_memdim_test.cpp
datos/: salidas crudas por semilla (rb2run = it1, rb2run_it2 = it2, mdrun = M1)
scripts/: agregación (summ_*.py, analisis_memdim.py)
Compilar: g++ -O2 -std=c++20 -I<lab>/include <fuente>.cpp  (necesita hyena_stack_lm.hpp y tf/models.hpp del laboratorio, sin modificar).
Entradas: models/s101..s103/{params.bin,alloc.bin} (pesos PackNet30 ya entrenados, incluidos; usar --models models/s101 etc.).
No se modificó DRHEN Lab, Hyena/SSM/H-A-H-A-H originales ni checkpoints.
