Experimento A (derivacion de configuraciones). Informe: RESULTADOS_A_derivacion.md
src/drhen_derive.cpp: compilar con g++ -O2 -std=c++20 -I<lab>/include; ejecutar ./der --seed 101 --models <dir con s101/alloc.bin> --out salida [--variants cabeza,grad,mag,rand,anti,full | grad@366,...]
datos/: derrun (principal), dersweep (barrido), previos (eval.csv reutilizados), Z0_s10x.bin (snapshots de Z0). Los .delta de Z1 se regeneran al ejecutar.
No se modifico DRHEN Lab, Hyena/SSM/H-A-H-A-H ni checkpoints existentes.
