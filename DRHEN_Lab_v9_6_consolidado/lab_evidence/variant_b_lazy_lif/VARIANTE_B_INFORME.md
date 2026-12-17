# DRHEN: Variante B, actualización diferida LIF

## Estado

Implementación experimental completada en una copia del laboratorio v6.1.2 con la instrumentación previa aplicada. No modifica el formato `.bin` ni los IDs persistidos de tipos neuronales.

## Regla de elegibilidad

La variante solo se activa cuando todas las neuronas vivas no-Input son LIF, sin homeostasis y sin ruido. Si se intenta activar en una red incompatible, `set_lazy_lif_enabled(true)` devuelve `false` y `lazy_lif_incompatibility_reason()` explica el primer motivo.

La variante solo usa el camino diferido cuando `plasticity_enabled == false`. Si el tick solicita aprendizaje, primero sincroniza los estados atrasados y ejecuta el camino convencional. Los eventos sinápticos siguen acumulándose en `acc_` para conservar el retardo de un tick.

## Implementación

- Lista de neuronas pendientes (`lazy_dirty_neurons_`) y marca para evitar duplicados.
- Solo se integran neuronas que recibieron entrada desde el tick anterior.
- El voltaje inactivo se recupera con decaimiento exponencial para los ticks omitidos.
- El período refractario se avanza por el número exacto de ticks omitidos.
- `flush_lazy_lif_states()` materializa los estados hasta el último tick completado sin consumir entradas pendientes.
- El estado experimental no se serializa en `.bin`; al cargar, se inicializa desactivado.
- Si se añade una neurona incompatible mientras está activada, se sincroniza el estado y se desactiva automáticamente.

## Verificación

Pruebas CTest rápidas: 8/8 superadas, también después de aplicar los dos parches desde una extracción limpia del ZIP original. La suite completa se intentó ejecutar, pero `learning_tests` excedió el límite de cinco minutos de esta sesión; no se declara como superada.

Pruebas nuevas:
- Equivalencia de spikes y potencial final en una red LIF determinista.
- Rechazo de ALIF, homeostasis y ruido.
- Transición temporal a aprendizaje convencional y regreso al modo diferido.

## Microbenchmark

Red sintética: 8 entradas, 120 neuronas ocultas LIF, 4 salidas; conectividad dispersa fija; sin ruido, homeostasis ni plasticidad. Entrada externa determinista cada 13 ticks. 50.000 ticks, cinco repeticiones, GCC 14.2 Release en Linux.

Resultados de `variant_b_benchmark.csv`:

| Variante | Mediana ns/tick | Integraciones en 50.000 ticks | Spikes totales |
|---|---:|---:|---:|
| Control | 2.633,86 | 6.200.000 | 76.936 |
| LIF diferido | 72,82 | 73.089 | 76.936 |

- Aceleración mediana del microbenchmark: 36,17x.
- Integraciones evitadas: 98,82 %.
- La verificación compara el conjunto de spikes en cada tick durante los 50.000 ticks y comprueba potenciales finales tras `flush_lazy_lif_states()`. Las medianas se calcularon con cinco repeticiones; los valores individuales están en el CSV.

**Interpretación limitada:** este resultado corresponde a una red sintética diseñada para actividad dispersa. No es una predicción del rendimiento de un agente real ni de Windows/MSVC. El bucle de decaimiento de trazas sigue recorriendo todas las neuronas, por lo que el resultado tampoco representa el techo de optimización.

## Compatibilidad con el modelo real

`reports/model_a.bin` (182 neuronas) no admite la variante B sin cambios: la primera incompatibilidad detectada es la neurona 8 con homeostasis activa. La API de diagnóstico informa esa razón. No se ha desactivado homeostasis ni modificado ese modelo para forzar el benchmark.

## Próximo experimento recomendado

1. Crear una copia de `model_a.bin` con homeostasis desactivada como variante de control específica, sin sobrescribir el original.
2. Comparar comportamiento y rendimiento con el agente/entorno real.
3. Diseñar por separado una versión diferida compatible con homeostasis. No reutilizar esta regla LIF pura, porque el umbral cambia con el tiempo y una neurona silenciosa puede disparar por evolución del umbral.
