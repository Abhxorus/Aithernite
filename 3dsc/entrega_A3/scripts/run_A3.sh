#!/bin/bash
# A3: T2=asociacion. Por semilla: scratch+grad(K=1000), luego grad(K=3000). Semillas en paralelo.
cd "$(dirname "$0")"; s=$1
./der3 --seed $s --models models --z0 derrun/s$s/Z0.bin --variants scratch,grad --budget 1000 --out derrun3/K1000/s$s > derrun3/K1000_s$s.log 2>&1
./der3 --seed $s --models models --z0 derrun/s$s/Z0.bin --variants grad --budget 3000 --out derrun3/K3000/s$s > derrun3/K3000_s$s.log 2>&1
echo FIN > derrun3/fin_s$s
