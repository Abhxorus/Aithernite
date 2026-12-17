# Confirmación del paso 4 (e-prop, 20 semillas)

Tareas: temporal_interval, temporal_order, xor_and. Semillas 1–20, curvas de 10 × 40. Comparable
de forma pareada con `../arch_lab_step3_confirm` (mismas semillas y episodios).

| Carpeta | Contenido |
|---|---|
| eprop | eprop_symmetric (tasa 0.001, Adam) y eprop_random (tasa 0.0003, Adam) |
| floor | eprop_symmetric con tasa 0: la red no cambia sus pesos (solo homeostasis) |

| Tarea | Piso | stab_all (STDP enrutado) | e-prop simétrico | e-prop aleatorio |
|---|---|---|---|---|
| temporal_interval | 84.2 % | 87.4 % | 79.1 % | 81.4 % |
| temporal_order | 95.8 % | 98.6 % | 96.2 % | 95.0 % |
| xor_and | 89.8 % | 96.0 % | 91.5 % | 86.8 % |

e-prop no supera al piso de forma consistente y queda por debajo del STDP enrutado en temporal_order
(p = 0.025) y xor_and (p = 0.001). El STDP enrutado supera al piso en temporal_order (+2.8 pp,
p = 0.006) y xor_and (+6.2 pp, p < 0.001).
