# Confirmación del paso 5 (e-prop supervisado, 20 semillas)

Tareas: temporal_interval, temporal_order, xor_and. Semillas 1–20, curvas de 10 × 40, evaluación limpia.
Comparable de forma pareada con `../arch_lab_step4_confirm` y `../arch_lab_step3_confirm`.

| Carpeta | Contenido |
|---|---|
| sup | eprop_sup_symmetric (tasa 0.001, Adam) y eprop_sup_random (tasa 0.0001, Adam) |

Calibración (semillas 101–104, 3 tareas): `../arch_lab_step5_tuning`. Simétrico 88.0–89.4 %, aleatorio 86.3–90.5 %.

| Tarea | Piso | stab_all (STDP enrutado) | e-prop recompensa (sim.) | e-prop supervisado (sim.) | e-prop supervisado (aleat.) |
|---|---|---|---|---|---|
| temporal_interval | 84.2 % | 87.4 % | 79.1 % | 76.0 % | 80.9 % |
| temporal_order | 95.8 % | 98.6 % | 96.2 % | 95.7 % | 96.6 % |
| xor_and | 89.8 % | 96.0 % | 91.5 % | 94.9 % | 88.5 % |

Diferencias pareadas, en puntos porcentuales [IC95] (victorias/derrotas por semilla):

| Comparación | temporal_interval | temporal_order | xor_and |
|---|---|---|---|
| supervisado simétrico − piso | −8.2 [−15.4, −0.9] | −0.1 [−2.3, +2.2] | +5.2 [+3.2, +7.1] (17/3) |
| supervisado simétrico − e-prop recompensa | −3.0 [−14.2, +8.2] | −0.5 [−2.5, +1.4] | +3.5 [+1.4, +5.5] |
| supervisado simétrico − stab_all | −11.3 [−21.7, −1.0] | −2.9 [−5.6, −0.2] | −1.1 [−3.2, +1.1] |
| supervisado aleatorio − piso | −3.2 [−12.5, +6.0] | +0.8 [−1.4, +3.0] | −1.3 [−3.0, +0.4] |
| supervisado aleatorio − stab_all | −6.4 [−15.7, +2.8] | −2.0 [−3.7, −0.4] | −7.5 [−10.7, −4.3] |

Aviso: en tareas de 2 acciones la recompensa ±1 ya identifica la acción correcta, así que la señal
supervisada lleva la misma información que la recompensa; cambia la ponderación del error y que no
hay línea base de recompensa. Este experimento no mide "más información", mide la forma de la señal.
