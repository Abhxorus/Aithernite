#!/bin/bash
# Curva de presupuesto A2b: solo gradiente, K de matriz = 1000,3000,8000,34848; semillas 101/102 en paralelo
cd "$(dirname "$0")"
s=$1
for K in 1000 3000 8000 34848; do
  ./der2 --seed $s --models models --z0 derrun/s$s/Z0.bin --variants grad --budget $K --out derrun2b/K$K/s$s > derrun2b/K${K}_s$s.log 2>&1
done
echo FIN > derrun2b/fin_s$s
