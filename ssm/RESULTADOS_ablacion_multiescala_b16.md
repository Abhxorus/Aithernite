# Ablación de inicialización temporal, copy-48, batch 16, 2000 pasos, lr 3e-3, semillas 101-105 (SSM 28,036 parámetros)
Código: DRHEN v9.5 (build propio con GCC 13.3, -O2). Pasos a 50 %: primer punto (cada 100 pasos) con ≥50 % de exactitud por símbolo en un lote de evaluación aparte.

| Variante | Exactitud por símbolo (semillas 101..105) | Media ± sd | Secuencia completa (media) | Pasos a 50 % |
|---|---|---|---|---|
| Base | 0.266 0.759 0.283 0.306 0.954 | 0.514 ± 0.321 | 0.223 | nunca, 1100, nunca, nunca, 800 |
| Multiescala con atenuación de dr | 0.994 0.991 0.940 0.988 0.986 | 0.980 ± 0.023 | 0.922 | 500, 600, 800, 500, 600 |
| Multiescala sin atenuación de dr | 0.956 0.964 0.933 0.993 0.984 | 0.966 ± 0.024 | 0.877 | 600, 700, 700, 500, 600 |
