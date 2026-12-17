# Hyena en el laboratorio (copy-48 y copy-128)

Hyena orden 2, 27,376 parámetros (SSM 28,036; TinyGPT ~28,032), batch 16, lr 3e-3, 3000 pasos, semillas 101-105.

| Tarea | Exactitud por símbolo | Secuencia completa | Tiempo/corrida |
|---|---|---|---|
| copy-48 | 1.000 en 5/5 | 1.000 | ~168 s |
| copy-128 | 1.000 en 5/5 | 1.000 | ~463 s |

Pasos hasta 99 % (medido cada 100): copy-48 300-400; copy-128 300-400. SSM multiescala copy-128: mediana 2600 pasos.
