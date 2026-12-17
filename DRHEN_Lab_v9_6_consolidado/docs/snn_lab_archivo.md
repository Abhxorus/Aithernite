# Laboratorio SNN: archivo (congelado)

> **Estado (v8.3): pausada, no descartada.** Se conserva como registro de la investigación. Se retomaría solo
> si aparece una tarea con información temporal o por eventos donde pueda aportar algo medible. Pendiente al
> retomarla: SNN con lectura por entropía cruzada en la batería `drhen_seq_bench` (misma señal que MLP, GRU y
> TinyGPT; ver `docs/seq_bench.md`).


Estado: **congelado** desde la versión 7.10 (noviembre de 2026). El código C++ no se modifica ni se
mueve: el proyecto de Visual Studio/CMake sigue compilando como antes. La línea de trabajo activa pasa
al laboratorio de agentes (`agent_lab/`, ver `docs/agent_lab.md`). Se retomará el laboratorio SNN solo si
un experimento nuevo lo justifica.

## Qué contiene la versión estable

- Núcleo `Network`/`Agent`: neuronas LIF/ALIF, ticks, STDP con dopamina, homeostasis, E/I, plasticidad
  estructural (sinaptogénesis, neurogénesis, poda) y puerta G de crecimiento.
- Formato DRHN v5/v6/v7 (v7 añade retardo sináptico 1–255 y byte de compartimento; con retardo 1 es
  idéntico a v6).
- Laboratorio de arquitecturas (`drhen_arch_lab`, pasos 1–7): `SpikingBrain`, controles no espiking
  (`MlpBrain`), tareas de habilidad, lógica, temporales y de lenguaje (`nextchar`), codificadores y
  decodificadores, lectura entrenada, estabilización, e-prop (recompensa y supervisado), motor de
  inferencia por eventos (`FrozenEventNet`) y banco de costos (`drhen_cost_bench`).
- Pruebas: 39 casos del laboratorio de arquitecturas y 11 suites de CTest (verificadas con g++ en Linux;
  **pendiente verificar en MSVC/Visual Studio**).
- Huella del núcleo: `tools/snn_huella/` (HUELLA_OK verificada al congelar).

## Notas obtenidas (resumen honesto)

1. **Casi todo el rendimiento viene del reservorio**: red aleatoria con homeostasis y retardos más una
   lectura entrenada. La plasticidad local (STDP) aporta poco; la mejor regla de red fue STDP enrutado con
   estabilización (`stab_all`).
2. **e-prop**: con recompensa no superó al piso; la versión supervisada ayudó solo en `xor_and`.
3. **Lenguaje (`nextchar`)**: con 27 acciones y recompensa ±1 todas las arquitecturas aprenden despacio
   (mejor 37,6 % frente a 60,1 % del techo de orden 2). Falta el entrenamiento supervisado con entropía
   cruzada (no hecho).
4. **Costo**: la hipótesis "saltarse multiplicaciones hace más barata a la SNN en CPU" quedó **refutada**
   para estas tareas. El motor por eventos es 4,4–7,3 veces más rápido que la simulación densa, pero la SNN
   sigue siendo 25–45 veces más lenta que el control más pequeño en `xor_and` y 20–40 veces en las tareas
   temporales. Solo en estas últimas el número de operaciones es del mismo orden. Una ventaja real exigiría
   hardware que explote la dispersión de eventos, no medido aquí.
5. **Plasticidad estructural**: en la prueba de autorregulación de tamaño (3 tamaños, 5 semillas, 200
   episodios) la puerta G no autorizó crecimiento en ninguna corrida; sin G hubo nacimientos, pero la poda
   superó los nacimientos y no hubo convergencia de tamaños. No se evaluó como variable controlada dentro
   del laboratorio de arquitecturas.
6. **Sin evidencia** de que este camino escale a un modelo de lenguaje ni de que supere a un modelo
   cuantizado convencional en CPU.

## Pendientes heredados (no se pierden)

- Control de pesos ternarios dentro del laboratorio C++.
- Lectura supervisada por entropía cruzada para `nextchar` y `nextchar3`. **Atendido en parte en v8.1** con el control transformer (`docs/transformer_lab.md`); falta aplicarla a las propias SNN.
- Pruebas de retención/aprendizaje continuo (diseñadas en `docs/plan_agente_expertos.md`, sección 6).
- Verificación en MSVC y `learning_tests` en Visual Studio.

## Cómo reproducir

Ver `README.md` (compilación) y `tools/snn_huella/LEEME.md` (huella). Informes históricos: `reports/`.
